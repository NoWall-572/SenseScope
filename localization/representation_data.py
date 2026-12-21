"""Read the fixed within-band split and preserve the original frame order."""

import csv
import gzip
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from privacy_objective import BAND_DEVICES, csi_to_tensor

SPLITS = (
    "base_train",
    "calibration_pool",
    "localization_validation",
    "attacker_auxiliary",
    "final_test",
)
SPLIT_SEED = 20260812


def read_blocks(root: Path, band: int, entries: list[dict]):
    """Validate the complete block partition before selecting any examples."""
    index = {r["path"]: r for r in entries if r["band"] == band and "frames" in r}
    assignments = next(r for r in entries if r["band"] == band and "counts" in r)
    expected = {
        (name, i)
        for name, row in index.items()
        for i in range((row["frames"] + 99) // 100)
    }
    totals = Counter()
    blocks = []
    devices = BAND_DEVICES[f"{band}MHz"]
    with gzip.open(
        root / assignments["path"], "rt", encoding="utf-8", newline=""
    ) as stream:
        for row in csv.DictReader(stream):
            name, part = row["source_file"], row["split"]
            block, start, stop = (int(row[k]) for k in ("block_id", "start", "stop"))
            if (name, block) not in expected:
                raise ValueError(f"Unknown or repeated block: {name} #{block}")
            expected.remove((name, block))
            file = index[name]
            if start != block * 100 or stop != min(start + 100, file["frames"]):
                raise ValueError(f"Invalid block boundaries: {name} #{block}")
            if part not in SPLITS or (file["kind"] == "test" and part != "final_test"):
                raise ValueError(f"Invalid partition: {name} #{block}")
            device = devices.index(Path(name).parent.name)
            blocks.append((name, start, stop, part, file["grid"] - 1, device))
            totals[part] += stop - start
    if (
        expected
        or totals != assignments["counts"]
        or len(blocks) != assignments["blocks"]
    ):
        raise ValueError(f"Incomplete split for {band} MHz")
    return blocks, totals


def load_pools(root: Path, band: int, entries: list[dict], wanted=SPLITS, limit=0):
    """Decode each recording once. For short runs sample as in the training protocol."""
    blocks, counts = read_blocks(root, band, entries)
    carriers = {40: 122, 80: 250}[band]
    pools, destinations = {}, {}
    for split in wanted:
        size = counts[split]
        # Recreate the original per-pool permutation before reading frame values.
        order = np.arange(size)
        if 0 < limit < size:
            order = np.random.default_rng(SPLIT_SEED).permutation(size)[:limit]
        dst = np.full(size, -1, dtype=np.int64)
        dst[order] = np.arange(len(order))
        destinations[split] = dst
        x = np.empty((len(order), 2, carriers, 4), np.float32)
        loc = np.empty(len(order), np.int64)
        pools[split] = (x, loc, np.empty_like(loc), loc)

    jobs = defaultdict(list)
    offsets = Counter()
    for name, start, stop, split, grid, device in blocks:
        if split not in pools:
            continue
        pos = offsets[split]
        offsets[split] += stop - start
        dest = destinations[split][pos : offsets[split]]
        for i in np.flatnonzero(dest >= 0):
            jobs[name].append((start + i, split, dest[i], grid, device))

    for name, rows in jobs.items():
        with np.load(root / name, allow_pickle=False) as f:
            features = f["features"]
        if features.dtype != np.complex64 or features.shape[1:] != (carriers, 4):
            raise ValueError(f"Incompatible BFM array: {name}")
        for index, split, dest, grid, device in rows:
            x, y, d, _ = pools[split]
            x[dest] = csi_to_tensor(features[index])
            y[dest], d[dest] = grid, device
    return pools
