"""Summarize CNN oracle sensitivity across deterministic random seeds."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import statistics
from typing import Dict, List, Sequence

import numpy as np


def describe(values: Sequence[float]) -> Dict:
    values = [float(value) for value in values]
    return {
        "values": values,
        "mean": float(np.mean(values)),
        "sample_std": float(statistics.stdev(values)) if len(values) > 1 else 0.0,
        "median": float(np.median(values)),
        "min": float(np.min(values)),
        "max": float(np.max(values)),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("inputs", nargs="+", type=Path)
    parser.add_argument("--tasks", default="identity80,location80")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parent / "results" / "cnn_oracle_multiseed_summary.json",
    )
    parser.add_argument(
        "--csv-output",
        type=Path,
        default=Path(__file__).resolve().parent / "results" / "cnn_oracle_multiseed.csv",
    )
    args = parser.parse_args()
    tasks = [value.strip() for value in args.tasks.split(",") if value.strip()]
    payloads = [json.loads(path.read_text(encoding="utf-8")) for path in args.inputs]
    seeds = [int(payload["seed"]) for payload in payloads]
    if len(seeds) != len(set(seeds)):
        raise ValueError(f"Duplicate seeds: {seeds}")
    order = np.argsort(seeds)
    payloads = [payloads[int(idx)] for idx in order]
    seeds = [seeds[int(idx)] for idx in order]

    output: Dict = {
        "seeds": seeds,
        "important_note": (
            "Seed variation measures optimization sensitivity only. All runs reuse the same "
            "captures, so it is not a deployment-generalization confidence interval."
        ),
        "tasks": {},
    }
    rows: List[Dict] = []
    for task in tasks:
        runs = [payload["experiments"][task] for payload in payloads]
        metrics = [run["test"] for run in runs]
        chance = 1.0 / (3 if task.startswith("identity") else 25)
        task_summary = {
            "chance_balanced_accuracy": chance,
            "accuracy": describe([metric["accuracy"] for metric in metrics]),
            "balanced_accuracy": describe(
                [metric["balanced_accuracy_present_classes"] for metric in metrics]
            ),
            "macro_f1": describe([metric["macro_f1_present_classes"] for metric in metrics]),
            "best_epoch": describe([run["best_epoch"] for run in runs]),
            "all_seeds_above_chance": bool(
                all(metric["balanced_accuracy_present_classes"] > chance for metric in metrics)
            ),
            "per_seed": [],
        }
        optional = {
            "top3_accuracy": "top3_accuracy",
            "median_grid_step_error": "median_grid_step_error",
            "p95_grid_step_error": "p95_grid_step_error",
        }
        for output_key, metric_key in optional.items():
            if all(metric_key in metric for metric in metrics):
                task_summary[output_key] = describe([metric[metric_key] for metric in metrics])
        for seed, run, metric in zip(seeds, runs, metrics):
            task_summary["per_seed"].append(
                {
                    "seed": seed,
                    "best_epoch": run["best_epoch"],
                    "accuracy": metric["accuracy"],
                    "balanced_accuracy": metric["balanced_accuracy_present_classes"],
                    "macro_f1": metric["macro_f1_present_classes"],
                }
            )
        output["tasks"][task] = task_summary
        rows.append(
            {
                "task": task,
                "chance_balanced_accuracy": chance,
                "balanced_accuracy_mean": task_summary["balanced_accuracy"]["mean"],
                "balanced_accuracy_sample_std": task_summary["balanced_accuracy"]["sample_std"],
                "balanced_accuracy_min": task_summary["balanced_accuracy"]["min"],
                "balanced_accuracy_max": task_summary["balanced_accuracy"]["max"],
                "all_seeds_above_chance": task_summary["all_seeds_above_chance"],
            }
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    with args.csv_output.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {args.output}")
    print(f"wrote {args.csv_output}")


if __name__ == "__main__":
    main()
