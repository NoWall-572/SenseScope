"""Leakage and utility baselines using strict file/grid-level protocols.

These are deliberately lightweight, reproducible CPU baselines.  They do not
replace the later neural coarse-output/representation audit, but they establish
whether the existing captures support the core raw-BFM oracle and independent
test-capture claims without random frame leakage.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import time
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    top_k_accuracy_score,
)
from sklearn.preprocessing import StandardScaler

from bfm_data import (
    BFMFile,
    DEVICE_ORDER,
    discover_files,
    grid_to_row_col,
    load_sampled_vectors,
)


def collect(
    items: Sequence[BFMFile],
    label_kind: str,
    limit_per_file: int,
    seed: int,
    bins: int,
    feature_mode: str,
) -> Tuple[np.ndarray, np.ndarray, List[Dict]]:
    xs: List[np.ndarray] = []
    ys: List[np.ndarray] = []
    groups: List[Dict] = []
    device_to_label = {device: idx for idx, device in enumerate(DEVICE_ORDER)}
    for item in items:
        x, _ = load_sampled_vectors(
            item,
            limit=limit_per_file,
            seed=seed,
            bins=bins,
            feature_mode=feature_mode,
        )
        if label_kind == "device":
            label = device_to_label[item.canonical_device]
        elif label_kind == "grid":
            label = item.grid - 1
        else:
            raise ValueError(label_kind)
        xs.append(x)
        ys.append(np.full(len(x), label, dtype=np.int64))
        groups.extend(
            {
                "path": str(item.path),
                "bandwidth_mhz": item.bandwidth_mhz,
                "device": item.canonical_device,
                "grid": item.grid,
            }
            for _ in range(len(x))
        )
    if not xs:
        raise RuntimeError("No samples selected")
    return np.concatenate(xs), np.concatenate(ys), groups


def fit_linear_classifier(x_train: np.ndarray, y_train: np.ndarray, seed: int):
    scaler = StandardScaler()
    x_train_scaled = scaler.fit_transform(x_train)
    model = SGDClassifier(
        loss="log_loss",
        penalty="l2",
        alpha=1e-4,
        max_iter=100,
        tol=1e-4,
        class_weight="balanced",
        average=True,
        random_state=seed,
        n_jobs=-1,
    )
    model.fit(x_train_scaled, y_train)
    return scaler, model


def evaluate(
    scaler,
    model,
    x: np.ndarray,
    y: np.ndarray,
    all_labels: Sequence[int],
    groups: Sequence[Dict],
) -> Dict:
    x_scaled = scaler.transform(x)
    pred = model.predict(x_scaled)
    present_labels = np.unique(y)
    per_class_recall = [float(np.mean(pred[y == label] == label)) for label in present_labels]
    result = {
        "samples": int(len(y)),
        "accuracy": float(accuracy_score(y, pred)),
        "balanced_accuracy_present_classes": float(np.mean(per_class_recall)),
        "macro_f1_present_classes": float(
            f1_score(y, pred, labels=present_labels, average="macro", zero_division=0)
        ),
        "confusion_matrix_counts": confusion_matrix(y, pred, labels=all_labels).tolist(),
    }
    if len(model.classes_) > 3:
        # Rank unnormalized scores, avoiding saturation in the logistic transform.
        result["top3_accuracy"] = float(
            top_k_accuracy_score(y, model.decision_function(x_scaled), k=3, labels=model.classes_)
        )

    per_file = defaultdict(lambda: {"correct": 0, "total": 0})
    per_device = defaultdict(lambda: {"correct": 0, "total": 0})
    for truth, guess, group in zip(y, pred, groups):
        per_file[group["path"]]["correct"] += int(truth == guess)
        per_file[group["path"]]["total"] += 1
        per_device[group["device"]]["correct"] += int(truth == guess)
        per_device[group["device"]]["total"] += 1
    result["per_file_accuracy"] = {
        key: value["correct"] / value["total"] for key, value in sorted(per_file.items())
    }
    result["per_device_accuracy"] = {
        key: value["correct"] / value["total"] for key, value in sorted(per_device.items())
    }
    return result


def add_grid_error_metrics(result: Dict, scaler, model, x, y) -> None:
    pred = model.predict(scaler.transform(x))
    errors = []
    for truth, guess in zip(y, pred):
        truth_rc = np.asarray(grid_to_row_col(int(truth) + 1))
        guess_rc = np.asarray(grid_to_row_col(int(guess) + 1))
        errors.append(float(np.linalg.norm(truth_rc - guess_rc)))
    result["grid_error_assumption"] = "1..25 are row-major 5x5 grid centers; one grid step is 1 m"
    result["median_grid_step_error"] = float(np.median(errors))
    result["p90_grid_step_error"] = float(np.quantile(errors, 0.90))
    result["p95_grid_step_error"] = float(np.quantile(errors, 0.95))


def identity_within_bandwidth(
    files: Sequence[BFMFile], bandwidth: int, limit: int, seed: int, bins: int, feature_mode: str
) -> Dict:
    loc = [item for item in files if item.bandwidth_mhz == bandwidth and item.kind == "loc"]
    train_items = [item for item in loc if 1 <= item.grid <= 15]
    val_items = [item for item in loc if 16 <= item.grid <= 20]
    test_items = [item for item in loc if 21 <= item.grid <= 25]
    x_train, y_train, _ = collect(train_items, "device", limit, seed, bins, feature_mode)
    x_val, y_val, g_val = collect(val_items, "device", limit, seed, bins, feature_mode)
    x_test, y_test, g_test = collect(test_items, "device", limit, seed, bins, feature_mode)
    scaler, model = fit_linear_classifier(x_train, y_train, seed)
    labels = list(range(len(DEVICE_ORDER)))
    return {
        "protocol": "device/collection-source classification; grids 1-15 train, 16-20 validation, 21-25 test",
        "bandwidth_mhz": bandwidth,
        "class_names": list(DEVICE_ORDER),
        "feature": f"{feature_mode} complex BFM, {bins} normalized subcarrier bins",
        "train_samples": int(len(y_train)),
        "validation": evaluate(scaler, model, x_val, y_val, labels, g_val),
        "test": evaluate(scaler, model, x_test, y_test, labels, g_test),
        "interpretation_limit": "Device is partially confounded with capture date/session; this is distinguishability, not instance-general identity.",
    }


def identity_cross_bandwidth(
    files: Sequence[BFMFile], train_bw: int, test_bw: int, limit: int, seed: int, bins: int, feature_mode: str
) -> Dict:
    train_items = [
        item for item in files if item.bandwidth_mhz == train_bw and item.kind == "loc"
    ]
    test_items = [
        item for item in files if item.bandwidth_mhz == test_bw and item.kind == "loc"
    ]
    x_train, y_train, _ = collect(train_items, "device", limit, seed, bins, feature_mode)
    x_test, y_test, g_test = collect(test_items, "device", limit, seed, bins, feature_mode)
    scaler, model = fit_linear_classifier(x_train, y_train, seed)
    labels = list(range(len(DEVICE_ORDER)))
    return {
        "protocol": "train on one bandwidth collection, test on the other after canonical MAC mapping",
        "train_bandwidth_mhz": train_bw,
        "test_bandwidth_mhz": test_bw,
        "class_names": list(DEVICE_ORDER),
        "feature": f"{feature_mode} complex BFM, {bins} normalized subcarrier bins",
        "train_samples": int(len(y_train)),
        "test": evaluate(scaler, model, x_test, y_test, labels, g_test),
        "interpretation_limit": "Bandwidth, capture round, dates, and schema all change together; do not interpret causally as bandwidth alone.",
    }


def location_independent_test(
    files: Sequence[BFMFile], bandwidth: int, limit: int, seed: int, bins: int, feature_mode: str
) -> Dict:
    train_items = [
        item for item in files if item.bandwidth_mhz == bandwidth and item.kind == "loc"
    ]
    test_items = [
        item for item in files if item.bandwidth_mhz == bandwidth and item.kind == "test"
    ]
    x_train, y_train, _ = collect(train_items, "grid", limit, seed, bins, feature_mode)
    x_test, y_test, g_test = collect(
        test_items, "grid", max(limit, 512), seed, bins, feature_mode
    )
    scaler, model = fit_linear_classifier(x_train, y_train, seed)
    result = evaluate(scaler, model, x_test, y_test, list(range(25)), g_test)
    add_grid_error_metrics(result, scaler, model, x_test, y_test)
    return {
        "protocol": "train on all Loc files; test only on separately named independent test captures",
        "bandwidth_mhz": bandwidth,
        "train_samples": int(len(y_train)),
        "tested_grids": sorted({item.grid for item in test_items}),
        "test_files": len(test_items),
        "feature": f"{feature_mode} complex BFM, {bins} normalized subcarrier bins",
        "test": result,
        "interpretation_limit": "Independent test captures cover only the listed grids; balanced metrics are over present classes, not all 25.",
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--material-root", type=Path, default=Path(__file__).resolve().parents[1] / "data")
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent / "results" / "baseline_metrics.json")
    parser.add_argument("--limit-per-file", type=int, default=256)
    parser.add_argument("--bins", type=int, default=64)
    parser.add_argument("--seed", type=int, default=20260802)
    parser.add_argument("--feature-mode", choices=("rms_ri", "raw_ri"), default="rms_ri")
    parser.add_argument(
        "--tasks",
        default="identity40,identity80,location40,location80,cross40to80,cross80to40",
        help="Comma-separated subset of identity40, identity80, location40, location80, cross40to80, cross80to40",
    )
    args = parser.parse_args()
    tasks = {task.strip() for task in args.tasks.split(",") if task.strip()}
    files = discover_files(args.material_root, {b for b in (40, 80) if any(str(b) in t for t in tasks)})
    started = time.time()
    results: Dict[str, Dict] = {
        "seed": args.seed,
        "limit_per_file": args.limit_per_file,
        "bins": args.bins,
        "feature_mode": args.feature_mode,
        "source_root": os.path.relpath(args.material_root, Path.cwd()).replace("\\", "/"),
        "experiments": {},
    }
    runners = {
        "identity40": lambda: identity_within_bandwidth(files, 40, args.limit_per_file, args.seed, args.bins, args.feature_mode),
        "identity80": lambda: identity_within_bandwidth(files, 80, args.limit_per_file, args.seed, args.bins, args.feature_mode),
        "location40": lambda: location_independent_test(files, 40, args.limit_per_file, args.seed, args.bins, args.feature_mode),
        "location80": lambda: location_independent_test(files, 80, args.limit_per_file, args.seed, args.bins, args.feature_mode),
        "cross40to80": lambda: identity_cross_bandwidth(files, 40, 80, args.limit_per_file, args.seed, args.bins, args.feature_mode),
        "cross80to40": lambda: identity_cross_bandwidth(files, 80, 40, args.limit_per_file, args.seed, args.bins, args.feature_mode),
    }
    unknown = tasks - set(runners)
    if unknown:
        raise ValueError(f"Unknown tasks: {sorted(unknown)}")
    for name in runners:
        if name not in tasks:
            continue
        print(f"running {name} ...", flush=True)
        task_started = time.time()
        results["experiments"][name] = runners[name]()
        results["experiments"][name]["runtime_seconds"] = time.time() - task_started
        print(f"finished {name} in {time.time() - task_started:.1f}s", flush=True)
    results["runtime_seconds"] = time.time() - started
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
