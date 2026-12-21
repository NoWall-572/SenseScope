from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import numpy as np

from bfm_localization import (
    EXPECTED_DEVICES,
    evaluate_model,
    load_checkpoint,
    load_protocol_splits,
    save_confusion_figure,
    write_csv,
)


def parse_args() -> argparse.Namespace:
    package_root = Path(__file__).resolve().parents[1] / "runs"
    parser = argparse.ArgumentParser(description="Evaluate delivered BFM localization models.")
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--model-root", type=Path, help="Folder containing models/ (default: data root)")
    parser.add_argument("--output-dir", type=Path, default=package_root / "evaluation")
    parser.add_argument("--bandwidth", choices=["40", "80", "both"], default="both")
    parser.add_argument("--max-samples-per-file", type=int, default=800)
    parser.add_argument("--max-test-samples-per-file", type=int, default=0)
    parser.add_argument("--self-test-fraction", type=float, default=0.10)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cpu", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device("cpu" if args.cpu or not torch.cuda.is_available() else "cuda")
    bandwidths = ("40", "80") if args.bandwidth == "both" else (args.bandwidth,)
    rows = []
    details = {}

    for bandwidth in bandwidths:
        splits = load_protocol_splits(
            args.data_root,
            bandwidth,
            args.max_samples_per_file,
            args.max_test_samples_per_file,
            args.self_test_fraction,
            args.seed,
        )
        model_dir = (args.model_root or args.data_root) / "models" / f"{bandwidth}MHz"
        figure_dir = args.output_dir / "figures" / f"{bandwidth}MHz"
        # Each device's evaluation samples are appended in manifest order.
        masks = {
            target: np.repeat(
                [r["evaluation_source"] == "independent_test_file" for r in splits["split_manifest"]
                 if r["device"] == target],
                [r["evaluation_count"] for r in splits["split_manifest"] if r["device"] == target],
            ) for target in EXPECTED_DEVICES[bandwidth]
        }
        global_model = load_checkpoint(model_dir / "global_baseline.safetensors", device)
        global_eval = splits["all_evaluation"]
        global_metrics = evaluate_model(
            global_model, global_eval[0], global_eval[1], args.batch_size, device, np.concatenate(list(masks.values()))
        )
        rows.append(
            {
                "bandwidth_mhz": bandwidth,
                "target_device": "all",
                "model": "global_baseline",
                "accuracy": global_metrics["accuracy"],
                "accuracy_percent": 100.0 * global_metrics["accuracy"],
                "evaluation_samples": global_metrics["sample_count"],
                "balanced_accuracy": global_metrics["balanced_accuracy"],
                "independent_samples": global_metrics["independent_samples"],
                "independent_accuracy": global_metrics["independent_accuracy"],
                "within_file_samples": global_metrics["within_file_samples"],
                "within_file_accuracy": global_metrics["within_file_accuracy"],
            }
        )
        save_confusion_figure(
            figure_dir / "confusion_global_baseline.png",
            global_metrics["confusion_matrix"],
            f"{bandwidth} MHz global baseline",
        )
        details[bandwidth] = {"global": global_metrics, "targets": {}}

        for target in EXPECTED_DEVICES[bandwidth]:
            model = load_checkpoint(model_dir / f"adapted_{target}.safetensors", device)
            target_eval = splits["by_target"][target]["evaluation"]
            metrics = evaluate_model(model, target_eval[0], target_eval[1], args.batch_size, device, masks[target])
            details[bandwidth]["targets"][target] = metrics
            rows.append(
                {
                    "bandwidth_mhz": bandwidth,
                    "target_device": target,
                    "model": f"adapted_{target}",
                    "accuracy": metrics["accuracy"],
                    "accuracy_percent": 100.0 * metrics["accuracy"],
                    "evaluation_samples": metrics["sample_count"],
                    "balanced_accuracy": metrics["balanced_accuracy"],
                    "independent_samples": metrics["independent_samples"],
                    "independent_accuracy": metrics["independent_accuracy"],
                    "within_file_samples": metrics["within_file_samples"],
                    "within_file_accuracy": metrics["within_file_accuracy"],
                }
            )
            save_confusion_figure(
                figure_dir / f"confusion_adapted_{target}.png",
                metrics["confusion_matrix"],
                f"{bandwidth} MHz adapted device {target}",
            )

    results_dir = args.output_dir / "results"
    write_csv(
        results_dir / "reevaluated_accuracy.csv",
        rows,
        [
            "bandwidth_mhz",
            "target_device",
            "model",
            "accuracy",
            "accuracy_percent",
            "evaluation_samples",
            "balanced_accuracy",
            "independent_samples",
            "independent_accuracy",
            "within_file_samples",
            "within_file_accuracy",
        ],
    )
    with (results_dir / "reevaluated_metrics.json").open("w", encoding="utf-8") as handle:
        json.dump(details, handle, ensure_ascii=False, indent=2)
    print(f"Evaluation complete: {results_dir.resolve()}")


if __name__ == "__main__":
    main()
