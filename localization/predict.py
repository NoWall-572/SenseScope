from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
import torch

from bfm_localization import SUBCARRIERS, feature_to_tensor, load_checkpoint, load_records


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Predict grid labels for one BFM capture.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--bandwidth", choices=["40", "80"], required=True)
    parser.add_argument("--output-csv", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--cpu", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device("cpu" if args.cpu or not torch.cuda.is_available() else "cuda")
    model = load_checkpoint(args.checkpoint, device)
    records = load_records(args.input)
    if not records or records[0]["features"].shape != (SUBCARRIERS[args.bandwidth], 4):
        raise ValueError("Capture is empty or does not match the requested bandwidth")
    features = np.stack(
        [feature_to_tensor(record["features"], SUBCARRIERS[args.bandwidth]) for record in records]
    ).astype(np.float32)

    rows = []
    model.eval()
    with torch.no_grad():
        for start in range(0, len(features), args.batch_size):
            batch = torch.from_numpy(features[start : start + args.batch_size]).to(device)
            probability = torch.softmax(model(batch), dim=1)
            confidence, prediction = probability.max(dim=1)
            for offset, (grid, score) in enumerate(zip(prediction.cpu(), confidence.cpu())):
                rows.append(
                    {
                        "sample_index": start + offset,
                        "predicted_grid": int(grid.item()) + 1,
                        "confidence": float(score.item()),
                    }
                )

    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    with args.output_csv.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=["sample_index", "predicted_grid", "confidence"]
        )
        writer.writeheader()
        writer.writerows(rows)
    print(f"Predicted {len(rows)} samples: {args.output_csv.resolve()}")


if __name__ == "__main__":
    main()
