"""Shared, read-only data utilities for the BFM experiment audit.

The raw MAC suffix is a capture identifier, not the stable device identity.
In particular, the iPad and phone use different suffixes in the 40 MHz and
80 MHz collections.  This module centralizes the mapping so experiments do
not accidentally treat a bandwidth change as a new device.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import json
import re
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np


RAW_MAC_TO_DEVICE: Dict[str, str] = {
    "2A": "ipad",
    "08": "ipad",
    "C4": "phone",
    "1C": "phone",
    "75": "laptop",
}

EXPECTED_MAC_BY_BANDWIDTH: Dict[int, Dict[str, str]] = {
    40: {"ipad": "2A", "phone": "C4", "laptop": "75"},
    80: {"ipad": "08", "phone": "1C", "laptop": "75"},
}

DEVICE_ORDER: Tuple[str, ...] = ("ipad", "phone", "laptop")

FILE_RE = re.compile(
    r"^(?P<date>\d{4})_(?P<raw_mac>[0-9A-Fa-f]{2})_"
    r"(?P<kind>Loc|test)_(?P<grid>\d+)\.npz$"
)


@dataclass(frozen=True)
class BFMFile:
    path: Path
    bandwidth_mhz: int
    date: str
    raw_mac: str
    canonical_device: str
    kind: str
    grid: int


def infer_bandwidth(path: Path) -> int:
    for parent in (path, *path.parents):
        match = re.search(r"bfm_dataset_(40|80)MHz", parent.name)
        if match:
            return int(match.group(1))
    raise ValueError(f"Cannot infer bandwidth from path: {path}")


def parse_bfm_file(path: Path) -> BFMFile:
    match = FILE_RE.match(path.name)
    if not match:
        raise ValueError(f"Unexpected BFM filename: {path.name}")
    raw_mac = match.group("raw_mac").upper()
    if raw_mac not in RAW_MAC_TO_DEVICE:
        raise ValueError(f"Unknown MAC suffix {raw_mac} in {path}")
    return BFMFile(
        path=path,
        bandwidth_mhz=infer_bandwidth(path),
        date=match.group("date"),
        raw_mac=raw_mac,
        canonical_device=RAW_MAC_TO_DEVICE[raw_mac],
        kind=match.group("kind").lower(),
        grid=int(match.group("grid")),
    )


def discover_files(material_root: Path, require_bands=()) -> List[BFMFile]:
    files: List[BFMFile] = []
    for bandwidth in (40, 80):
        root = material_root / f"bfm_dataset_{bandwidth}MHz"
        if not root.exists():
            continue
        for path in sorted(root.rglob("*.npz")):
            files.append(parse_bfm_file(path))
    if require_bands:
        manifest = Path(__file__).resolve().parents[1] / "assets" / "manifest.json"
        index = json.loads(manifest.read_text(encoding="utf-8"))
        for band in set(require_bands):
            expected = {row["path"] for row in index["captures"] if row["band"] == band}
            actual = {f.path.relative_to(material_root).as_posix() for f in files if f.bandwidth_mhz == band}
            if not expected or actual != expected:
                raise ValueError(f"Expected the complete {band} MHz training and test set. "
                                 f"Run python tools/fetch_data.py --subset captures --band {band} "
                                 f"--root \"{material_root}\"")
    return files


def load_records(path: Path) -> List[dict]:
    """Decode a single capture without executing serialized Python objects."""
    with np.load(path, allow_pickle=False) as z:
        features = z["features"]
        metadata = z["metadata_json"]
        labels = {k: z[k] for k in z.files if k.startswith("label_")}
    n = len(features)
    if features.dtype != np.complex64 or features.ndim != 3 or features.shape[1:] not in ((122, 4), (250, 4)):
        raise ValueError(f"Unexpected feature shape or dtype in {path}")
    if metadata.shape != (n,) or any(a.shape != (n,) for a in labels.values()):
        raise ValueError(f"Record lengths disagree in {path}")
    return [
        dict(features=features[i], metadata=json.loads(meta),
             **{k: int(values[i]) for k, values in labels.items()})
        for i, meta in enumerate(metadata)
    ]


def record_subposition(record: dict) -> Optional[int]:
    metadata = record.get("metadata")
    if isinstance(metadata, dict):
        value = metadata.get("position")
    elif isinstance(metadata, str):
        value = metadata.rsplit("_", 1)[-1]
    else:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def record_date(record: dict, fallback: str) -> str:
    metadata = record.get("metadata")
    if isinstance(metadata, dict):
        return str(metadata.get("date", fallback))
    if isinstance(metadata, str) and "_" in metadata:
        return metadata.split("_", 1)[0]
    return fallback


# Freeze the original per-capture RNG offsets without retaining machine paths.
SAMPLING_OFFSETS = json.loads(
    (Path(__file__).resolve().parents[1] / "assets" / "sampling_offsets.json").read_text(encoding="utf-8")
)


def sample_indices(length: int, limit: int, seed: int, salt: str) -> np.ndarray:
    if length <= limit:
        return np.arange(length, dtype=np.int64)
    # Python's hash is process-randomized, so use stable bytes for the salt.
    salt_value = SAMPLING_OFFSETS.get(salt)
    if salt_value is None:
        salt_value = sum((i + 1) * byte for i, byte in enumerate(salt.encode("utf-8")))
    rng = np.random.default_rng(seed + salt_value)
    return np.sort(rng.choice(length, size=limit, replace=False))


def frames_to_vectors(
    frames: np.ndarray, bins: int = 64, feature_mode: str = "rms_ri"
) -> np.ndarray:
    """Convert complex BFM frames to normalized fixed-width real vectors.

    Resampling on a normalized subcarrier axis makes the same baseline usable
    for both 122-subcarrier (40 MHz) and 250-subcarrier (80 MHz) files.  The
    transform retains both real and imaginary components; unlike the legacy
    fingerprint loader it never casts complex values directly to float.
    """

    frames = np.asarray(frames)
    if frames.ndim != 3 or frames.shape[2] != 4:
        raise ValueError(f"Expected (frames, subcarriers, 4), got {frames.shape}")
    if not np.iscomplexobj(frames):
        raise ValueError("Expected complex-valued BFM frames")

    frames = frames.astype(np.complex64, copy=False)
    if feature_mode == "rms_ri":
        rms = np.sqrt(np.mean(np.abs(frames) ** 2, axis=1, keepdims=True))
        frames = frames / np.maximum(rms, np.float32(1e-8))
    elif feature_mode != "raw_ri":
        raise ValueError(f"Unknown feature mode: {feature_mode}")

    source_len = frames.shape[1]
    target = np.linspace(0.0, source_len - 1.0, bins, dtype=np.float32)
    lower = np.floor(target).astype(np.int64)
    upper = np.minimum(lower + 1, source_len - 1)
    weight = (target - lower).reshape(1, bins, 1)
    sampled = frames[:, lower, :] * (1.0 - weight) + frames[:, upper, :] * weight

    real_imag = np.concatenate([sampled.real, sampled.imag], axis=2)
    return real_imag.reshape(real_imag.shape[0], -1).astype(np.float32, copy=False)


def load_sampled_vectors(
    item: BFMFile,
    limit: int,
    seed: int,
    bins: int,
    feature_mode: str = "rms_ri",
    allowed_subpositions: Optional[Sequence[int]] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    records = load_records(item.path)
    candidate_indices: Iterable[int] = range(len(records))
    if allowed_subpositions is not None:
        allowed = set(allowed_subpositions)
        candidate_indices = [
            idx for idx, record in enumerate(records) if record_subposition(record) in allowed
        ]
    candidate_indices = np.asarray(list(candidate_indices), dtype=np.int64)
    if candidate_indices.size == 0:
        return np.empty((0, bins * 8), dtype=np.float32), candidate_indices
    chosen_local = sample_indices(
        len(candidate_indices), limit=limit, seed=seed, salt=item.path.stem
    )
    chosen = candidate_indices[chosen_local]
    frames = np.stack([np.asarray(records[idx]["features"]) for idx in chosen], axis=0)
    return frames_to_vectors(frames, bins=bins, feature_mode=feature_mode), chosen


def grid_to_row_col(grid: int) -> Tuple[int, int]:
    """Return zero-based coordinates under the documented row-major assumption."""

    if not 1 <= grid <= 25:
        raise ValueError(f"Grid must be in 1..25, got {grid}")
    return divmod(grid - 1, 5)
