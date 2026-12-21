from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import torch
from safetensors.torch import save_file

from bfm_localization import (
    EXPECTED_DEVICES,
    WiFiLocNet,
    evaluate_model,
    load_protocol_splits,
    save_confusion_figure,
    select_calibration_indices,
    set_seed,
    train_model,
    write_csv,
)


def train_bandwidth(args: argparse.Namespace, bandwidth: str, device: torch.device) -> dict:
    print(f"\nLoading {bandwidth} MHz data from {args.data_root} ...")
    splits = load_protocol_splits(
        data_root=args.data_root,
        bandwidth=bandwidth,
        max_samples_per_file=args.max_samples_per_file,
        max_test_samples_per_file=args.max_test_samples_per_file,
        self_test_fraction=args.self_test_fraction,
        seed=args.seed,
    )
    model_dir = args.output_dir / "models" / f"{bandwidth}MHz"
    figure_dir = args.output_dir / "figures" / f"{bandwidth}MHz"
    model_dir.mkdir(parents=True, exist_ok=True)

    train_x, train_y, _, _ = splits["global_train"]
    eval_x, eval_y, _, _ = splits["all_evaluation"]
    print(f"Global train: {train_x.shape}; global evaluation: {eval_x.shape}")

    global_model = train_model(
        WiFiLocNet(),
        train_x,
        train_y,
        epochs=args.epochs_global,
        learning_rate=args.lr_global,
        weight_decay=args.weight_decay,
        batch_size=args.batch_size,
        device=device,
        log_prefix=f"{bandwidth}MHz global",
    )
    save_file(global_model.state_dict(), model_dir / "global_baseline.safetensors")
    global_metrics = evaluate_model(global_model, eval_x, eval_y, args.batch_size, device)
    save_confusion_figure(
        figure_dir / "confusion_global_baseline.png",
        global_metrics["confusion_matrix"],
        f"{bandwidth} MHz global baseline",
    )
    rows = [
        {
            "bandwidth_mhz": bandwidth,
            "target_device": "all",
            "model": "global_baseline",
            "accuracy": global_metrics["accuracy"],
            "accuracy_percent": 100.0 * global_metrics["accuracy"],
            "evaluation_samples": global_metrics["sample_count"],
        }
    ]

    target_metrics = {}
    for target in EXPECTED_DEVICES[bandwidth]:
        target_train = splits["by_target"][target]["train"]
        target_evaluation = splits["by_target"][target]["evaluation"]
        calibration_indices = select_calibration_indices(
            target_train[1], args.finetune_fraction, args.seed
        )
        adapted_model = copy.deepcopy(global_model)
        adapted_model = train_model(
            adapted_model,
            target_train[0][calibration_indices],
            target_train[1][calibration_indices],
            epochs=args.epochs_finetune,
            learning_rate=args.lr_finetune,
            weight_decay=args.weight_decay,
            batch_size=args.batch_size,
            device=device,
            log_prefix=f"{bandwidth}MHz adapted {target}",
        )
        save_file(adapted_model.state_dict(), model_dir / f"adapted_{target}.safetensors")
        metrics = evaluate_model(
            adapted_model,
            target_evaluation[0],
            target_evaluation[1],
            args.batch_size,
            device,
        )
        target_metrics[target] = metrics
        rows.append(
            {
                "bandwidth_mhz": bandwidth,
                "target_device": target,
                "model": f"adapted_{target}",
                "accuracy": metrics["accuracy"],
                "accuracy_percent": 100.0 * metrics["accuracy"],
                "evaluation_samples": metrics["sample_count"],
            }
        )
        save_confusion_figure(
            figure_dir / f"confusion_adapted_{target}.png",
            metrics["confusion_matrix"],
            f"{bandwidth} MHz adapted device {target}",
        )

    return {
        "bandwidth_mhz": bandwidth,
        "global": global_metrics,
        "targets": target_metrics,
        "rows": rows,
        "split_manifest": splits["split_manifest"],
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train 25-grid BFM cross-session localization models."
    )
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parents[1] / "runs")
    parser.add_argument("--bandwidth", choices=["40", "80", "both"], default="both")
    parser.add_argument("--max-samples-per-file", type=int, default=800)
    parser.add_argument("--max-test-samples-per-file", type=int, default=0)
    parser.add_argument("--self-test-fraction", type=float, default=0.10)
    parser.add_argument("--finetune-fraction", type=float, default=0.10)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--epochs-global", type=int, default=20)
    parser.add_argument("--epochs-finetune", type=int, default=10)
    parser.add_argument("--lr-global", type=float, default=1e-3)
    parser.add_argument("--lr-finetune", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cpu", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = torch.device("cpu" if args.cpu or not torch.cuda.is_available() else "cuda")
    bandwidths = ("40", "80") if args.bandwidth == "both" else (args.bandwidth,)
    results = {bandwidth: train_bandwidth(args, bandwidth, device) for bandwidth in bandwidths}
    all_rows = [row for result in results.values() for row in result["rows"]]
    write_csv(
        args.output_dir / "results" / "localization_accuracy.csv",
        all_rows,
        [
            "bandwidth_mhz",
            "target_device",
            "model",
            "accuracy",
            "accuracy_percent",
            "evaluation_samples",
        ],
    )
    with (args.output_dir / "results" / "training_metrics.json").open(
        "w", encoding="utf-8"
    ) as handle:
        json.dump(results, handle, ensure_ascii=False, indent=2)
    print(f"\nTraining complete. Outputs: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
