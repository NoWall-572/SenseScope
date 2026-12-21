"""Privacy-utility audit for fixed low-privilege release policies.

The experiment reuses the strict row2 numeric-partition model protocol and
compares hard labels, probability transformations, and dwell-gated labels.  It
does not search thresholds.  The attacker observes an explicit abstain symbol
for dwell policies so that suppression is not silently treated as invisible.
"""

from __future__ import annotations

import argparse
from collections import OrderedDict
import json
from pathlib import Path
import time
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score

from bfm_data import BFMFile, discover_files
from run_cnn_oracles import balanced_present, channel_standardize, collect, train_model
from run_coarse_leakage import (
    attack_metrics,
    fine_to_coarse,
    model_factories,
    released_views,
)


POLICIES = (
    "hard",
    "prob_fp32",
    "prob_temp2",
    "prob_q2bit",
    "prob_q4bit",
    "dwell3",
    "dwell5",
)


def keep_first_per_file(
    x: np.ndarray, y: np.ndarray, groups: Sequence[Dict], limit: int
) -> Tuple[np.ndarray, np.ndarray, List[Dict]]:
    counts: Dict[str, int] = {}
    keep: List[int] = []
    for idx, group in enumerate(groups):
        path = group["path"]
        count = counts.get(path, 0)
        if count < limit:
            keep.append(idx)
            counts[path] = count + 1
    selected = np.asarray(keep, dtype=np.int64)
    return x[selected], y[selected], [groups[idx] for idx in keep]


def transform_temperature(probabilities: np.ndarray, temperature: float) -> np.ndarray:
    powered = np.maximum(probabilities, 1e-12) ** (1.0 / temperature)
    return (powered / powered.sum(axis=1, keepdims=True)).astype(np.float32)


def quantize_binary(probabilities: np.ndarray, bits: int) -> np.ndarray:
    if probabilities.shape[1] != 2:
        raise ValueError("Binary probability quantization requires exactly two classes")
    levels = (1 << bits) - 1
    positive = np.rint(probabilities[:, 1] * levels) / levels
    return np.stack([1.0 - positive, positive], axis=1).astype(np.float32)


def dwell_release(hard: np.ndarray, groups: Sequence[Dict], dwell: int) -> np.ndarray:
    """Return [region0, region1, abstain] for every observed model sample."""
    output = np.zeros((len(hard), 3), dtype=np.float32)
    previous_path = None
    previous_label = None
    run_length = 0
    for idx, (label, group) in enumerate(zip(hard, groups)):
        path = group["path"]
        if path != previous_path or int(label) != previous_label:
            run_length = 1
        else:
            run_length += 1
        if run_length >= dwell:
            output[idx, int(label)] = 1.0
        else:
            output[idx, 2] = 1.0
        previous_path = path
        previous_label = int(label)
    return output


def release_views_for_split(
    hard: np.ndarray, onehot: np.ndarray, probabilities: np.ndarray, groups: Sequence[Dict]
) -> Dict[str, np.ndarray]:
    return {
        "hard": onehot.astype(np.float32),
        "prob_fp32": probabilities.astype(np.float32),
        "prob_temp2": transform_temperature(probabilities, 2.0),
        "prob_q2bit": quantize_binary(probabilities, 2),
        "prob_q4bit": quantize_binary(probabilities, 4),
        "dwell3": dwell_release(hard, groups, 3),
        "dwell5": dwell_release(hard, groups, 5),
    }


def utility_metrics(view: np.ndarray, truth: np.ndarray) -> Dict:
    if view.shape[1] == 2:
        delivered = np.ones(len(view), dtype=bool)
    else:
        delivered = view[:, 2] == 0.0
    prediction = np.argmax(view[:, :2], axis=1)
    result = {
        "samples": int(len(truth)),
        "coverage": float(delivered.mean()),
        "abstain_fraction": float(1.0 - delivered.mean()),
        "end_to_end_accuracy_abstain_wrong": float(np.mean(delivered & (prediction == truth))),
        "end_to_end_balanced_accuracy_abstain_wrong": float(
            np.mean(
                [
                    np.mean(delivered[truth == label] & (prediction[truth == label] == label))
                    for label in np.unique(truth)
                ]
            )
        ),
    }
    if delivered.any():
        result.update(
            delivered_accuracy=float(accuracy_score(truth[delivered], prediction[delivered])),
            delivered_balanced_accuracy=balanced_present(
                truth[delivered], prediction[delivered]
            ),
        )
    else:
        result.update(delivered_accuracy=None, delivered_balanced_accuracy=None)
    return result


def aggregate_blocks_generic(
    view: np.ndarray, y: np.ndarray, groups: Sequence[Dict], q: int
) -> Tuple[np.ndarray, np.ndarray, List[Dict]]:
    by_file: "OrderedDict[str, List[int]]" = OrderedDict()
    for idx, group in enumerate(groups):
        by_file.setdefault(group["path"], []).append(idx)
    features: List[np.ndarray] = []
    labels: List[int] = []
    block_groups: List[Dict] = []
    for indices in by_file.values():
        for start in range(0, len(indices) - q + 1, q):
            chosen = np.asarray(indices[start : start + q], dtype=np.int64)
            values = view[chosen]
            mean = values.mean(axis=0)
            feature = mean if q == 1 else np.concatenate([mean, values.std(axis=0)])
            features.append(feature.astype(np.float32, copy=False))
            labels.append(int(y[chosen[0]]))
            block_groups.append(groups[int(chosen[0])])
    if not features:
        raise RuntimeError(f"No complete non-overlapping q={q} blocks")
    return np.stack(features), np.asarray(labels), block_groups


def evaluate_attack(
    train_view: np.ndarray,
    train_y: np.ndarray,
    train_groups: Sequence[Dict],
    val_view: np.ndarray,
    val_y: np.ndarray,
    val_groups: Sequence[Dict],
    test_view: np.ndarray,
    test_y: np.ndarray,
    test_groups: Sequence[Dict],
    q: int,
    seed: int,
) -> Tuple[Dict, np.ndarray, np.ndarray, List[Dict]]:
    x_train, y_train, _ = aggregate_blocks_generic(train_view, train_y, train_groups, q)
    x_val, y_val, _ = aggregate_blocks_generic(val_view, val_y, val_groups, q)
    x_test, y_test, test_block_groups = aggregate_blocks_generic(
        test_view, test_y, test_groups, q
    )
    validation_scores: Dict[str, float] = {}
    fitted: Dict[str, object] = {}
    failures: Dict[str, str] = {}
    for name, factory in model_factories(seed).items():
        try:
            model = factory()
            model.fit(x_train, y_train)
            prediction = model.predict(x_val)
            validation_scores[name] = balanced_present(y_val, prediction)
            fitted[name] = model
        except Exception as error:
            failures[name] = type(error).__name__
    if not fitted:
        raise RuntimeError(f"All attackers failed for q={q}: {failures}")
    selected = max(validation_scores, key=validation_scores.get)
    prediction = np.asarray(fitted[selected].predict(x_test), dtype=np.int64)
    metrics = {
        "q": q,
        "train_blocks": int(len(y_train)),
        "validation_blocks": int(len(y_val)),
        "test_blocks": int(len(y_test)),
        "selected_attacker": selected,
        "validation_balanced_accuracy_by_attacker": validation_scores,
        "attacker_failures": failures,
        "accuracy": float(accuracy_score(y_test, prediction)),
        "balanced_accuracy_present_classes": balanced_present(y_test, prediction),
        "macro_f1_present_classes": float(
            f1_score(y_test, prediction, labels=np.unique(y_test), average="macro", zero_division=0)
        ),
    }
    return metrics, y_test, prediction, test_block_groups


def paired_file_bootstrap_delta(
    y: np.ndarray,
    variant_prediction: np.ndarray,
    hard_prediction: np.ndarray,
    groups: Sequence[Dict],
    seed: int,
    repetitions: int,
) -> Dict:
    clusters: "OrderedDict[str, List[int]]" = OrderedDict()
    for idx, group in enumerate(groups):
        clusters.setdefault(group["path"], []).append(idx)
    keys = list(clusters)
    rng = np.random.default_rng(seed)
    deltas: List[float] = []
    for _ in range(repetitions):
        sampled = rng.choice(keys, size=len(keys), replace=True)
        indices = np.concatenate(
            [np.asarray(clusters[str(key)], dtype=np.int64) for key in sampled]
        )
        deltas.append(
            balanced_present(y[indices], variant_prediction[indices])
            - balanced_present(y[indices], hard_prediction[indices])
        )
    values = np.asarray(deltas, dtype=np.float64)
    return {
        "method": "paired nonparametric bootstrap over independent test-capture files",
        "clusters": len(keys),
        "repetitions": repetitions,
        "median": float(np.median(values)),
        "ci95_low": float(np.quantile(values, 0.025)),
        "ci95_high": float(np.quantile(values, 0.975)),
        "fraction_above_zero": float(np.mean(values > 0.0)),
    }


def run(
    files: Sequence[BFMFile],
    bandwidth: int,
    seed: int,
    train_limit: int,
    attack_limit: int,
    bins: int,
    feature_mode: str,
    epochs: int,
    patience: int,
    batch_size: int,
    query_budgets: Sequence[int],
    bootstrap_repetitions: int,
) -> Dict:
    loc = [item for item in files if item.bandwidth_mhz == bandwidth and item.kind == "loc"]
    independent = [
        item for item in files if item.bandwidth_mhz == bandwidth and item.kind == "test"
    ]
    model_train = collect(loc, "grid", train_limit, seed, bins, feature_mode, (1, 2, 3))
    model_val = collect(loc, "grid", max(64, train_limit // 2), seed, bins, feature_mode, (4,))
    attack_train = keep_first_per_file(
        *collect(loc, "grid", 100_000, seed, bins, feature_mode, (4,)), attack_limit
    )
    attack_val = keep_first_per_file(
        *collect(loc, "grid", 100_000, seed, bins, feature_mode, (5,)), attack_limit
    )
    test = collect(independent, "grid", 100_000, seed, bins, feature_mode)

    x_model_train, y_model_train_fine, _ = model_train
    x_model_val, y_model_val_fine, _ = model_val
    x_attack_train, y_attack_train, g_attack_train = attack_train
    x_attack_val, y_attack_val, g_attack_val = attack_val
    x_test, y_test, g_test = test
    (
        x_model_train,
        x_model_val,
        x_attack_train,
        x_attack_val,
        x_test,
    ) = channel_standardize(
        x_model_train, x_model_val, x_attack_train, x_attack_val, x_test
    )
    y_model_train = fine_to_coarse(y_model_train_fine, "row2")
    y_model_val = fine_to_coarse(y_model_val_fine, "row2")
    model, history, best_epoch = train_model(
        x_model_train,
        y_model_train,
        x_model_val,
        y_model_val,
        2,
        epochs,
        patience,
        batch_size,
        seed,
    )

    train_hard, train_onehot, train_prob, _ = released_views(model, x_attack_train, batch_size)
    val_hard, val_onehot, val_prob, _ = released_views(model, x_attack_val, batch_size)
    test_hard, test_onehot, test_prob, _ = released_views(model, x_test, batch_size)
    train_views = release_views_for_split(train_hard, train_onehot, train_prob, g_attack_train)
    val_views = release_views_for_split(val_hard, val_onehot, val_prob, g_attack_val)
    test_views = release_views_for_split(test_hard, test_onehot, test_prob, g_test)
    coarse_truth = fine_to_coarse(y_test, "row2")

    payload_bits = {
        "hard": 1,
        "prob_fp32": 64,
        "prob_temp2": 64,
        "prob_q2bit": 2,
        "prob_q4bit": 4,
        "dwell3": 2,
        "dwell5": 2,
    }
    output: Dict = {
        "protocol": (
            "row2 numeric partition model: subpositions 1-3 train, 4 validation; "
            "release attacker: contiguous ordered prefix of subposition 4 train and 5 validation; "
            "separate test_* captures final test"
        ),
        "policy_boundary": (
            "row2 is a numeric grid-ID partition (1-10 vs 11-25); the report confirms 1m cells "
            "but does not confirm ID-to-coordinate ordering"
        ),
        "best_epoch": best_epoch,
        "history": history,
        "base_coarse_test": {
            "samples": int(len(coarse_truth)),
            "accuracy": float(accuracy_score(coarse_truth, test_hard)),
            "balanced_accuracy": balanced_present(coarse_truth, test_hard),
        },
        "release_policies": {},
        "limits": [
            "dwell is counted in consecutive observed model samples, not calibrated seconds",
            "dwell attackers observe an explicit abstain symbol",
            "temperature=2 is an invertible negative control, not a proposed privacy mechanism",
            "test captures cover only their recorded subset of grid IDs",
        ],
    }

    private: Dict[str, Dict[int, Tuple[np.ndarray, np.ndarray, List[Dict]]]] = {
        name: {} for name in POLICIES
    }
    for policy in POLICIES:
        print(f"  auditing release policy {policy}", flush=True)
        result = {
            "payload_bits_per_emitted_symbol_excluding_framing": payload_bits[policy],
            "utility": utility_metrics(test_views[policy], coarse_truth),
            "attacks": [],
        }
        for q in query_budgets:
            metrics, block_y, prediction, block_groups = evaluate_attack(
                train_views[policy],
                y_attack_train,
                g_attack_train,
                val_views[policy],
                y_attack_val,
                g_attack_val,
                test_views[policy],
                y_test,
                g_test,
                q,
                seed,
            )
            private[policy][q] = (block_y, prediction, block_groups)
            result["attacks"].append(metrics)
        output["release_policies"][policy] = result

    for policy in POLICIES:
        for entry in output["release_policies"][policy]["attacks"]:
            q = int(entry["q"])
            y_variant, pred_variant, groups_variant = private[policy][q]
            y_hard, pred_hard, groups_hard = private["hard"][q]
            if not np.array_equal(y_variant, y_hard) or [g["path"] for g in groups_variant] != [
                g["path"] for g in groups_hard
            ]:
                raise RuntimeError("Release views are not paired on identical test blocks")
            hard_ba = output["release_policies"]["hard"]["attacks"][
                list(query_budgets).index(q)
            ]["balanced_accuracy_present_classes"]
            entry["delta_balanced_accuracy_vs_hard"] = (
                entry["balanced_accuracy_present_classes"] - hard_ba
            )
            entry["paired_file_bootstrap_delta_vs_hard"] = paired_file_bootstrap_delta(
                y_variant,
                pred_variant,
                pred_hard,
                groups_variant,
                seed + q * 1009,
                bootstrap_repetitions,
            )
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--material-root", type=Path, default=Path(__file__).resolve().parents[1] / "data")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parent / "results" / "release_policy_audit.json",
    )
    parser.add_argument("--bandwidth", type=int, choices=(40, 80), default=80)
    parser.add_argument("--query-budgets", default="1,5,10,20,50")
    parser.add_argument("--limit-per-file", type=int, default=128)
    parser.add_argument("--attack-limit-per-file", type=int, default=128)
    parser.add_argument("--bins", type=int, default=64)
    parser.add_argument("--feature-mode", choices=("rms_ri", "raw_ri"), default="raw_ri")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--seed", type=int, default=20260802)
    parser.add_argument("--bootstrap-repetitions", type=int, default=1000)
    args = parser.parse_args()

    torch.set_num_threads(max(1, min(8, torch.get_num_threads())))
    query_budgets = [int(value) for value in args.query_budgets.split(",") if value.strip()]
    files = discover_files(args.material_root, [args.bandwidth])
    started = time.time()
    experiment = run(
        files,
        args.bandwidth,
        args.seed,
        args.limit_per_file,
        args.attack_limit_per_file,
        args.bins,
        args.feature_mode,
        args.epochs,
        args.patience,
        args.batch_size,
        query_budgets,
        args.bootstrap_repetitions,
    )
    output = {
        "seed": args.seed,
        "bandwidth_mhz": args.bandwidth,
        "query_budgets": query_budgets,
        "policies": list(POLICIES),
        "limit_per_file": args.limit_per_file,
        "attack_limit_per_file": args.attack_limit_per_file,
        "experiment": experiment,
        "runtime_seconds": time.time() - started,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {args.output}", flush=True)


if __name__ == "__main__":
    main()
