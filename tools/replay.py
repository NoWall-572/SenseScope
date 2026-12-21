"""Reproduce the lighting service evaluation from the frozen 25-cell locators."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import secrets
import sys

import numpy as np
import torch

from fetch_data import DATA, ROOT, REVISION, fetch

sys.path.insert(0, str(ROOT / "localization"))
sys.path.insert(0, str(ROOT / "experiments"))
from bfm_data import parse_bfm_file
from bfm_localization import SUBCARRIERS, feature_to_tensor, load_checkpoint
from capability_policy import CapabilityPolicyService


def replay_band(root, rows, band):
    captures = [r for r in rows if r["band"] == band and r.get("kind") == "test"]
    count = sum(r["frames"] for r in captures)
    service = CapabilityPolicyService(secrets.token_bytes(32))
    locators = {r["target"]: load_checkpoint(root / r["path"], torch.device("cpu"))
                for r in rows if r["band"] == band and "target" in r}
    variants = ("global", "calibrated")
    tokens = {v: service.issue_token(app_id="lighting.example", purpose="lighting",
                                     recipient="local", ttl_seconds=3600, query_budget=count)
              for v in variants}
    confusion = {v: np.zeros((2, 2), dtype=np.int64) for v in variants}
    for r in captures:
        item = parse_bfm_file(root / r["path"])
        truth = int(item.grid > 10)
        with np.load(item.path, allow_pickle=False) as z:
            frames = z["features"]
        if frames.shape != (r["frames"], SUBCARRIERS[str(band)], 4):
            raise ValueError(f"Unexpected capture dimensions: {item.path}")
        for start in range(0, len(frames), 128):
            x = torch.from_numpy(np.stack([feature_to_tensor(f, SUBCARRIERS[str(band)])
                                          for f in frames[start:start + 128]]))
            for v, target in zip(variants, ("all", item.raw_mac)):
                with torch.inference_mode():
                    predictions = locators[target](x).argmax(dim=1).tolist()
                for cell in predictions:
                    result = service.authorize_query(
                        tokens[v].token, caller_app_id="lighting.example",
                        requested_purpose="lighting", requested_recipient="local",
                        trusted_fine_grid_prediction=cell + 1,
                    )
                    confusion[v][truth, result["region"]] += 1
    summary = {"frames": count, "captures": len(captures),
               "cells": len({r["grid"] for r in captures})}
    for name, matrix in confusion.items():
        if matrix.sum() != count or (matrix.sum(axis=1) == 0).any():
            raise ValueError("Replay requires all frames and both ground-truth regions")
        ba = float(np.mean(np.diag(matrix) / matrix.sum(axis=1)))
        summary[name] = {"balanced_accuracy": ba, "confusion_matrix": matrix.tolist()}
        print(f"{band} MHz | {name:10} | {count:,} frames | region BA {ba:.2%}")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--band", choices=["40", "80", "both"], default="both")
    parser.add_argument("--root", type=Path, default=DATA)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--output", type=Path, default=ROOT / "runs" / "replay.json")
    args = parser.parse_args()
    torch.set_num_threads(min(4, torch.get_num_threads()))
    rows = fetch(args.band, "replay", args.root, offline=args.offline)
    report = {"revision": REVISION, "profile": "row2-v1", "bands": {}}
    for band in sorted({r["band"] for r in rows}):
        report["bands"][str(band)] = replay_band(args.root, rows, band)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
