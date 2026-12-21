"""Aggregate repeated coarse-leakage runs without treating seeds as new data."""

from __future__ import annotations

import argparse
import csv
import json
import os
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
    parser.add_argument("--bandwidth", default="80MHz")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parent / "results" / "coarse_leakage_multiseed_summary.json",
    )
    parser.add_argument(
        "--csv-output",
        type=Path,
        default=Path(__file__).resolve().parent / "results" / "coarse_leakage_multiseed.csv",
    )
    args = parser.parse_args()

    runs: List[Dict] = []
    for path in args.inputs:
        payload = json.loads(path.read_text(encoding="utf-8"))
        runs.append(
            {
                "seed": int(payload["seed"]),
                "source": os.path.relpath(path, Path.cwd()).replace("\\", "/"),
                "experiment": payload["experiments"][args.bandwidth],
            }
        )
    runs.sort(key=lambda item: item["seed"])
    seeds = [item["seed"] for item in runs]
    if len(seeds) != len(set(seeds)):
        raise ValueError(f"Duplicate seeds: {seeds}")
    if len(runs) < 2:
        raise ValueError("At least two repeated runs are required")

    policies = {run["experiment"]["policy"] for run in runs}
    if len(policies) != 1:
        raise ValueError(f"Mixed policies cannot be aggregated: {sorted(policies)}")
    policy = next(iter(policies))
    class_count = {"row5": 5, "col5": 5, "row2": 2, "col2": 2, "block2": 9}[policy]
    chance = 1.0 / class_count

    val_utility = [run["experiment"]["coarse_utility"]["validation_balanced_accuracy"] for run in runs]
    test_utility = [run["experiment"]["coarse_utility"]["test_balanced_accuracy"] for run in runs]
    utility_gate = {
        "definition": (
            f"mean validation BA >= chance+0.10 ({chance + 0.10:.3f}) and every seed "
            f"above {class_count}-class chance ({chance:.3f})"
        ),
        "pass": bool(
            np.mean(val_utility) >= chance + 0.10 and np.min(val_utility) > chance
        ),
    }

    rows: List[Dict] = []
    grouped: Dict[str, Dict] = {}
    for view in ("hard", "prob", "repr"):
        grouped[view] = {}
        qs = [int(entry["q"]) for entry in runs[0]["experiment"]["release_views"][view]]
        for q in qs:
            entries = []
            hard_entries = []
            for run in runs:
                entry = next(
                    item for item in run["experiment"]["release_views"][view] if int(item["q"]) == q
                )
                entries.append((run, entry))
                hard_entries.append(
                    next(
                        item
                        for item in run["experiment"]["release_views"]["hard"]
                        if int(item["q"]) == q
                    )
                )
            advantages = [
                entry["attack"]["attack_advantage_over_semantic_prior_balanced_accuracy"]
                for _, entry in entries
            ]
            attack_ba = [entry["attack"]["balanced_accuracy_present_classes"] for _, entry in entries]
            semantic_ba = [entry["semantic_prior"]["balanced_accuracy_present_classes"] for _, entry in entries]
            ci_lows = [entry["cluster_bootstrap"]["advantage"]["ci95_low"] for _, entry in entries]
            ci_highs = [entry["cluster_bootstrap"]["advantage"]["ci95_high"] for _, entry in entries]
            if view == "hard":
                reference = "semantic_prior"
                relevant_advantages = advantages
                relevant_ci_lows = ci_lows
                relevant_ci_highs = ci_highs
            else:
                reference = "strongest_hard_release_attack_at_same_q"
                relevant_advantages = [
                    entry["attack"]["balanced_accuracy_present_classes"]
                    - hard_entry["attack"]["balanced_accuracy_present_classes"]
                    for (_, entry), hard_entry in zip(entries, hard_entries)
                ]
                relevant_ci_lows = []
                relevant_ci_highs = []
                for (_, entry), hard_entry in zip(entries, hard_entries):
                    view_draws = np.asarray(
                        entry["cluster_bootstrap"]["attack_balanced_accuracy_draws"]
                    )
                    hard_draws = np.asarray(
                        hard_entry["cluster_bootstrap"]["attack_balanced_accuracy_draws"]
                    )
                    paired = view_draws - hard_draws
                    relevant_ci_lows.append(float(np.quantile(paired, 0.025)))
                    relevant_ci_highs.append(float(np.quantile(paired, 0.975)))
            positive_count = int(np.sum(np.asarray(relevant_advantages) > 0.0))
            significant_count = int(np.sum(np.asarray(relevant_ci_lows) > 0.0))
            robust_gate = bool(
                np.mean(relevant_advantages) >= 0.05
                and positive_count == len(runs)
                and significant_count >= 3
            )
            details = [
                {
                    "seed": run["seed"],
                    "selected_attacker": entry["selected_attacker"],
                    "advantage_over_semantic_prior": advantage,
                    "relevant_incremental_reference": reference,
                    "relevant_incremental_advantage": relevant_advantage,
                    "relevant_incremental_cluster_bootstrap_ci95": [relevant_low, relevant_high],
                }
                for (run, entry), advantage, relevant_advantage, relevant_low, relevant_high in zip(
                    entries,
                    advantages,
                    relevant_advantages,
                    relevant_ci_lows,
                    relevant_ci_highs,
                )
            ]
            grouped[view][str(q)] = {
                "attack_balanced_accuracy": describe(attack_ba),
                "semantic_prior_balanced_accuracy": describe(semantic_ba),
                "advantage": describe(advantages),
                "relevant_incremental_reference": reference,
                "relevant_incremental_advantage": describe(relevant_advantages),
                "positive_seed_count": positive_count,
                "cluster_ci_low_above_zero_seed_count": significant_count,
                "robust_leakage_gate": {
                    "definition": (
                        f"relative to {reference}: mean advantage >= 0.05, point advantage "
                        "positive in 5/5 seeds, "
                        "and file-cluster CI low > 0 in at least 3/5 seeds"
                    ),
                    "pass": robust_gate,
                },
                "per_seed": details,
            }
            rows.append(
                {
                    "view": view,
                    "q": q,
                    "advantage_mean": float(np.mean(advantages)),
                    "advantage_sample_std": float(statistics.stdev(advantages)),
                    "advantage_min": float(np.min(advantages)),
                    "advantage_max": float(np.max(advantages)),
                    "relevant_reference": reference,
                    "relevant_incremental_mean": float(np.mean(relevant_advantages)),
                    "relevant_incremental_sample_std": float(
                        statistics.stdev(relevant_advantages)
                    ),
                    "relevant_incremental_min": float(np.min(relevant_advantages)),
                    "relevant_incremental_max": float(np.max(relevant_advantages)),
                    "positive_seed_count": positive_count,
                    "ci_low_above_zero_seed_count": significant_count,
                    "robust_gate_pass": robust_gate,
                }
            )

    output = {
        "bandwidth": args.bandwidth,
        "policy": policy,
        "coarse_classes": class_count,
        "coarse_chance_balanced_accuracy": chance,
        "seeds": seeds,
        "important_note": (
            "Random initializations quantify optimization sensitivity; they are not independent "
            "capture sessions and do not increase the empirical deployment sample size."
        ),
        "sources": [run["source"] for run in runs],
        "coarse_utility": {
            "validation_balanced_accuracy": describe(val_utility),
            "test_balanced_accuracy": describe(test_utility),
            "gate": utility_gate,
        },
        "release_views": grouped,
        "robust_points": [
            {"view": row["view"], "q": row["q"]} for row in rows if row["robust_gate_pass"]
        ],
    }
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
