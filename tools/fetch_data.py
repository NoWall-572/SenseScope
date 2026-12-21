"""Fetch only the files needed by an experiment. Verified files work offline."""

from __future__ import annotations

import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
REPO = "NoWall-572/SenseScope-BFM"
REVISION = "50f9731133db8172f98f8d60844f10174e3d035f"
INDEX = json.loads((ROOT / "assets" / "manifest.json").read_text(encoding="utf-8"))


REPRESENTATION_REVISION = "12a69ab57ce2fe0997ac6e53941acbc20155c7a9"
REPRESENTATION = json.loads(
    (ROOT / "assets" / "representation.json").read_text(encoding="utf-8")
)


def select_files(band: str, subset: str, *, seeds=None, model=None) -> list[dict]:
    def matches(row):
        return band == "both" or row["band"] == int(band)

    captures = [r for r in INDEX["captures"] if matches(r)]
    models = [r for r in INDEX["models"] if matches(r)]
    if subset == "sample":
        return [min(captures, key=lambda r: r["bytes"])]
    if subset == "replay":
        return [r for r in captures if r["kind"] == "test"] + models
    if subset == "captures":
        return captures
    splits = [r for r in REPRESENTATION["splits"] if matches(r)]
    checkpoints = [
        r
        for r in REPRESENTATION["checkpoints"]
        if matches(r)
        and (seeds is None or r["seed"] in seeds)
        and (model is None or model == r["model"])
    ]
    if subset == "splits":
        return splits
    if subset == "training":
        return captures + splits
    if subset == "representation":
        if not checkpoints:
            raise ValueError(
                "No matching archived weights. See docs/REPRESENTATION.md for coverage."
            )
        return captures + splits + checkpoints
    if subset == "all":
        return captures + models + splits + checkpoints
    raise ValueError(f"Unknown subset {subset}")


def verified(path: Path, row: dict) -> bool:
    if not path.is_file() or path.stat().st_size != row["bytes"]:
        return False
    with path.open("rb") as f:
        digest = hashlib.sha256()
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
        return digest.hexdigest() == row["sha256"]


def fetch(
    band="both",
    subset="replay",
    root=DATA,
    *,
    offline=False,
    workers=4,
    seeds=None,
    model=None,
):
    """Download the pinned release into root, retaining the manifest's layout."""
    rows = select_files(band, subset, seeds=seeds, model=model)
    root = Path(root).resolve()
    print(
        f"{subset} | {band} MHz | {len(rows)} files | "
        f"{sum(r['bytes'] for r in rows) / 1e6:.2f} MB including cached files",
        flush=True,
    )

    def obtain(row):
        name = row["path"]
        path = root / name
        if not path.resolve().is_relative_to(root):
            raise ValueError(f"Path outside data directory: {name}")
        if verified(path, row):
            return
        if offline:
            raise RuntimeError(f"Missing or corrupt file in offline mode: {name}")
        from huggingface_hub import hf_hub_download

        hf_hub_download(
            repo_id=REPO,
            repo_type="dataset",
            revision=REPRESENTATION_REVISION
            if name.startswith("representation/")
            else REVISION,
            filename=name,
            local_dir=root,
            token=False,
            force_download=path.exists(),
            etag_timeout=30,
        )
        if not verified(path, row):
            raise RuntimeError(f"SHA-256 verification failed: {name}")

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i, _ in enumerate(pool.map(obtain, rows), start=1):
            if i % 10 == 0 or i == len(rows):
                print(f"Verified {i}/{len(rows)}", flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--band", choices=["40", "80", "both"], default="both")
    parser.add_argument(
        "--subset",
        choices=[
            "sample",
            "replay",
            "captures",
            "splits",
            "training",
            "representation",
            "all",
        ],
        default="replay",
    )
    parser.add_argument("--root", type=Path, default=DATA)
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=4)
    parser.add_argument(
        "--offline", action="store_true", help="Verify without contacting the Hub"
    )
    args = parser.parse_args()
    rows = fetch(
        args.band, args.subset, args.root, offline=args.offline, workers=args.workers
    )
    if args.subset == "sample":
        import numpy as np

        path = args.root / rows[0]["path"]
        with np.load(path, allow_pickle=False) as z:
            x = z["features"]
            print(f"{path.name} | {x.shape} | {x.dtype}")


if __name__ == "__main__":
    main()
