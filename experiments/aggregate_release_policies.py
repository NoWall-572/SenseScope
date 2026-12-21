"""Aggregate fixed release-policy audits over optimization seeds."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import statistics
from typing import Dict, List, Sequence

import numpy as np


def describe(values: Sequence[float]) -> Dict:
    numbers = [float(value) for value in values]
    return {
        "values": numbers,
        "mean": float(np.mean(numbers)),
        "sample_std": float(statistics.stdev(numbers)) if len(numbers) > 1 else 0.0,
        "median": float(np.median(numbers)),
        "min": float(np.min(numbers)),
        "max": float(np.max(numbers)),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("inputs", nargs="+", type=Path)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parent / "results" / "release_policy_multiseed_summary.json",
    )
    parser.add_argument(
        "--csv-output",
        type=Path,
        default=Path(__file__).resolve().parent / "results" / "release_policy_multiseed.csv",
    )
    args = parser.parse_args()
    payloads = [json.loads(path.read_text(encoding="utf-8")) for path in args.inputs]
    payloads.sort(key=lambda item: int(item["seed"]))
    seeds = [int(item["seed"]) for item in payloads]
    if len(seeds) != len(set(seeds)):
        raise ValueError(f"Duplicate seeds: {seeds}")
    if len(payloads) < 2:
        raise ValueError("At least two runs are required")
    bandwidths = {int(item["bandwidth_mhz"]) for item in payloads}
    policy_sets = {tuple(item["policies"]) for item in payloads}
    budgets = {tuple(item["query_budgets"]) for item in payloads}
    if len(bandwidths) != 1 or len(policy_sets) != 1 or len(budgets) != 1:
        raise ValueError("Runs must share bandwidth, policies, and query budgets")
    policies = list(next(iter(policy_sets)))
    query_budgets = list(next(iter(budgets)))

    output: Dict = {
        "bandwidth_mhz": next(iter(bandwidths)),
        "seeds": seeds,
        "query_budgets": query_budgets,
        "important_note": (
            "Seeds measure optimization sensitivity on reused captures, not independent-session "
            "deployment generalization. Negative privacy deltas mean less fine-grid attack BA than hard."
        ),
        "release_policies": {},
        "robust_privacy_improvements": [],
        "robust_privacy_regressions": [],
    }
    rows: List[Dict] = []
    for policy in policies:
        runs = [item["experiment"]["release_policies"][policy] for item in payloads]
        utilities = [run["utility"] for run in runs]
        summary: Dict = {
            "payload_bits_per_emitted_symbol_excluding_framing": runs[0][
                "payload_bits_per_emitted_symbol_excluding_framing"
            ],
            "utility": {
                key: describe([value[key] for value in utilities])
                for key in (
                    "coverage",
                    "end_to_end_accuracy_abstain_wrong",
                    "end_to_end_balanced_accuracy_abstain_wrong",
                )
            },
            "attacks": {},
        }
        for q in query_budgets:
            entries = [next(row for row in run["attacks"] if int(row["q"]) == q) for run in runs]
            attack_ba = [entry["balanced_accuracy_present_classes"] for entry in entries]
            deltas = [entry["delta_balanced_accuracy_vs_hard"] for entry in entries]
            ci_lows = [entry["paired_file_bootstrap_delta_vs_hard"]["ci95_low"] for entry in entries]
            ci_highs = [entry["paired_file_bootstrap_delta_vs_hard"]["ci95_high"] for entry in entries]
            negative_count = int(np.sum(np.asarray(deltas) < 0.0))
            positive_count = int(np.sum(np.asarray(deltas) > 0.0))
            significant_reduction_count = int(np.sum(np.asarray(ci_highs) < 0.0))
            significant_increase_count = int(np.sum(np.asarray(ci_lows) > 0.0))
            robust_improvement = bool(
                np.mean(deltas) <= -0.05
                and negative_count == len(entries)
                and significant_reduction_count >= 3
            )
            robust_regression = bool(
                np.mean(deltas) >= 0.05
                and positive_count == len(entries)
                and significant_increase_count >= 3
            )
            summary["attacks"][str(q)] = {
                "balanced_accuracy": describe(attack_ba),
                "delta_balanced_accuracy_vs_hard": describe(deltas),
                "negative_seed_count": negative_count,
                "positive_seed_count": positive_count,
                "cluster_ci_high_below_zero_seed_count": significant_reduction_count,
                "cluster_ci_low_above_zero_seed_count": significant_increase_count,
                "robust_privacy_improvement_gate": {
                    "definition": "mean delta <= -0.05, negative in 5/5 seeds, CI high < 0 in >=3/5 seeds",
                    "pass": robust_improvement,
                },
                "robust_privacy_regression_gate": {
                    "definition": "mean delta >= +0.05, positive in 5/5 seeds, CI low > 0 in >=3/5 seeds",
                    "pass": robust_regression,
                },
                "per_seed": [
                    {
                        "seed": seed,
                        "selected_attacker": entry["selected_attacker"],
                        "balanced_accuracy": entry["balanced_accuracy_present_classes"],
                        "delta_vs_hard": entry["delta_balanced_accuracy_vs_hard"],
                        "paired_file_ci95": [
                            entry["paired_file_bootstrap_delta_vs_hard"]["ci95_low"],
                            entry["paired_file_bootstrap_delta_vs_hard"]["ci95_high"],
                        ],
                    }
                    for seed, entry in zip(seeds, entries)
                ],
            }
            point = {"policy": policy, "q": q}
            if robust_improvement:
                output["robust_privacy_improvements"].append(point)
            if robust_regression:
                output["robust_privacy_regressions"].append(point)
            rows.append(
                {
                    "policy": policy,
                    "q": q,
                    "payload_bits": summary[
                        "payload_bits_per_emitted_symbol_excluding_framing"
                    ],
                    "coverage_mean": summary["utility"]["coverage"]["mean"],
                    "utility_balanced_accuracy_mean": summary["utility"][
                        "end_to_end_balanced_accuracy_abstain_wrong"
                    ]["mean"],
                    "attack_balanced_accuracy_mean": float(np.mean(attack_ba)),
                    "attack_balanced_accuracy_sample_std": float(statistics.stdev(attack_ba)),
                    "delta_vs_hard_mean": float(np.mean(deltas)),
                    "delta_vs_hard_sample_std": float(statistics.stdev(deltas)),
                    "robust_privacy_improvement": robust_improvement,
                    "robust_privacy_regression": robust_regression,
                }
            )
        output["release_policies"][policy] = summary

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
