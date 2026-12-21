"""Coarse-to-fine release-view leakage audit on existing BFM captures.

The authorized task is a five-row or five-column coarse location result.  A
low-privilege application sees either hard labels, probabilities, or a shared
96-D representation and tries to recover the 25-grid location.  All splits
are defined by capture subposition and the final evaluation uses only the
separately named test captures.
"""

from __future__ import annotations

import argparse
from collections import OrderedDict
import io
import json
from pathlib import Path
import time
from typing import Callable, Dict, List, Sequence, Tuple

import numpy as np
import torch
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.neural_network import MLPClassifier
from sklearn.neighbors import NearestCentroid
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

from bfm_data import BFMFile, DEVICE_ORDER, discover_files, grid_to_row_col
from run_cnn_oracles import (
    SmallBFMCNN,
    balanced_present,
    channel_standardize,
    collect,
    train_model,
)


def fine_to_coarse(y: np.ndarray, policy: str) -> np.ndarray:
    y = np.asarray(y, dtype=np.int64)
    if policy == "row5":
        return y // 5
    if policy == "col5":
        return y % 5
    if policy == "row2":
        return (y // 5 >= 2).astype(np.int64)
    if policy == "col2":
        return (y % 5 >= 2).astype(np.int64)
    if policy == "block2":
        return (y // 5 // 2) * 3 + (y % 5 // 2)
    raise ValueError(policy)


def policy_classes(policy: str) -> int:
    return {"row5": 5, "col5": 5, "row2": 2, "col2": 2, "block2": 9}[policy]


def fallback_grid(region: int, policy: str) -> int:
    candidates = np.arange(25, dtype=np.int64)
    matches = candidates[fine_to_coarse(candidates, policy) == region]
    if len(matches) == 0:
        raise ValueError(f"Policy {policy} has empty region {region}")
    return int(matches[0])


@torch.no_grad()
def released_views(
    model: SmallBFMCNN, x: np.ndarray, batch_size: int
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    model.eval()
    loader = DataLoader(TensorDataset(torch.from_numpy(x)), batch_size=batch_size, shuffle=False)
    logits_all: List[np.ndarray] = []
    repr_all: List[np.ndarray] = []
    for (batch,) in loader:
        logits, representation = model.forward_views(batch)
        logits_all.append(logits.cpu().numpy())
        repr_all.append(representation.cpu().numpy())
    logits = np.concatenate(logits_all)
    shifted = logits - logits.max(axis=1, keepdims=True)
    probs = np.exp(shifted)
    probs /= probs.sum(axis=1, keepdims=True)
    hard = logits.argmax(axis=1)
    onehot = np.eye(logits.shape[1], dtype=np.float32)[hard]
    return hard, onehot, probs.astype(np.float32), np.concatenate(repr_all).astype(np.float32)


@torch.no_grad()
def benchmark_model(model: SmallBFMCNN, x: np.ndarray, bandwidth: int, bins: int) -> Dict:
    model.eval()
    samples = {
        "batch1": torch.from_numpy(x[:1]),
        "batch32": torch.from_numpy(x[: min(32, len(x))]),
    }
    results: Dict = {}
    for name, sample in samples.items():
        for _ in range(20):
            model(sample)
        repetitions = 200 if name == "batch1" else 100
        elapsed_ms: List[float] = []
        for _ in range(repetitions):
            started = time.perf_counter()
            model(sample)
            elapsed_ms.append((time.perf_counter() - started) * 1000.0)
        values = np.asarray(elapsed_ms)
        results[name] = {
            "batch_size": int(len(sample)),
            "repetitions": repetitions,
            "median_batch_latency_ms": float(np.median(values)),
            "p95_batch_latency_ms": float(np.quantile(values, 0.95)),
            "median_per_sample_ms": float(np.median(values) / len(sample)),
        }
    buffer = io.BytesIO()
    torch.save(model.state_dict(), buffer)
    subcarriers = 122 if bandwidth == 40 else 250
    return {
        "device": "cpu",
        "torch_threads": torch.get_num_threads(),
        "parameter_count": int(sum(parameter.numel() for parameter in model.parameters())),
        "state_dict_bytes": len(buffer.getvalue()),
        "latency": results,
        "numeric_payload_bytes_excluding_serialization": {
            "original_complex_bfm_frame": subcarriers * 4 * 8,
            "resampled_model_input": bins * 8 * 4,
            "hard_label_minimum": 1,
            "probability_float32": int(model.classifier[4].out_features) * 4,
            "representation_float32": 96 * 4,
        },
        "payload_caveat": "Excludes timestamps, framing, JSON/Protobuf overhead and transport security.",
    }


def aggregate_blocks(
    view: np.ndarray,
    y: np.ndarray,
    groups: Sequence[Dict],
    q: int,
    coarse_classes: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[Dict]]:
    by_file: "OrderedDict[str, List[int]]" = OrderedDict()
    for idx, group in enumerate(groups):
        by_file.setdefault(group["path"], []).append(idx)
    features: List[np.ndarray] = []
    labels: List[int] = []
    coarse_outputs: List[int] = []
    block_groups: List[Dict] = []
    for indices in by_file.values():
        for start in range(0, len(indices) - q + 1, q):
            chosen = np.asarray(indices[start : start + q], dtype=np.int64)
            values = view[chosen]
            mean = values.mean(axis=0)
            feature = mean if q == 1 else np.concatenate([mean, values.std(axis=0)])
            features.append(feature.astype(np.float32, copy=False))
            labels.append(int(y[chosen[0]]))
            # The authorized region is the majority/mean hard output encoded in
            # the first five dimensions of every release view bundle.
            coarse_outputs.append(int(np.argmax(values[:, :coarse_classes].mean(axis=0))))
            block_groups.append(groups[int(chosen[0])])
    if not features:
        raise RuntimeError(f"No complete non-overlapping q={q} blocks")
    return np.stack(features), np.asarray(labels), np.asarray(coarse_outputs), block_groups


def model_factories(seed: int) -> Dict[str, Callable[[], object]]:
    return {
        "nearest_centroid": lambda: make_pipeline(StandardScaler(), NearestCentroid()),
        "shrinkage_lda": lambda: make_pipeline(
            StandardScaler(), LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")
        ),
        "logistic": lambda: make_pipeline(
            StandardScaler(),
            LogisticRegression(
                solver="lbfgs", max_iter=500, class_weight="balanced", random_state=seed
            ),
        ),
        "random_forest": lambda: RandomForestClassifier(
            n_estimators=100,
            min_samples_leaf=2,
            max_features="sqrt",
            class_weight="balanced_subsample",
            random_state=seed,
            n_jobs=-1,
        ),
        "mlp": lambda: make_pipeline(
            StandardScaler(),
            MLPClassifier(
                hidden_layer_sizes=(64,),
                activation="relu",
                solver="adam",
                alpha=1e-3,
                batch_size="auto",
                learning_rate_init=1e-3,
                max_iter=150,
                early_stopping=True,
                validation_fraction=0.15,
                n_iter_no_change=10,
                random_state=seed,
            ),
        ),
    }


def region_priors(x: np.ndarray, y: np.ndarray, coarse_out: np.ndarray, policy: str) -> Dict[int, int]:
    true_coarse = fine_to_coarse(y, policy)
    priors: Dict[int, int] = {}
    for region in range(policy_classes(policy)):
        eligible = y[(coarse_out == region) & (true_coarse == region)]
        if len(eligible):
            values, counts = np.unique(eligible, return_counts=True)
            priors[region] = int(values[np.argmax(counts)])
        else:
            priors[region] = fallback_grid(region, policy)
    return priors


def fit_region_models(
    factory: Callable[[], object],
    x: np.ndarray,
    y: np.ndarray,
    coarse_out: np.ndarray,
    policy: str,
) -> Tuple[Dict[int, object], Dict[int, int]]:
    true_coarse = fine_to_coarse(y, policy)
    priors = region_priors(x, y, coarse_out, policy)
    models: Dict[int, object] = {}
    for region in range(policy_classes(policy)):
        mask = (coarse_out == region) & (true_coarse == region)
        if mask.sum() >= 2 and len(np.unique(y[mask])) >= 2:
            model = factory()
            class_counts = np.unique(y[mask], return_counts=True)[1]
            # Shrinkage LDA still needs at least two examples per observed
            # class for a meaningful covariance estimate.  At large q some
            # regions contain only one complete calibration block per grid.
            if (
                "lineardiscriminantanalysis" in getattr(model, "named_steps", {})
                and int(class_counts.min()) < 2
            ):
                continue
            model.fit(x[mask], y[mask])
            models[region] = model
    return models, priors


def region_predict(
    models: Dict[int, object], priors: Dict[int, int], x: np.ndarray, coarse_out: np.ndarray
) -> np.ndarray:
    pred = np.empty(len(x), dtype=np.int64)
    for region in sorted(priors):
        mask = coarse_out == region
        if not mask.any():
            continue
        if region in models:
            pred[mask] = models[region].predict(x[mask])
        else:
            pred[mask] = priors[region]
    return pred


def grid_errors(y: np.ndarray, pred: np.ndarray) -> List[float]:
    return [
        float(
            np.linalg.norm(
                np.asarray(grid_to_row_col(int(truth) + 1))
                - np.asarray(grid_to_row_col(int(guess) + 1))
            )
        )
        for truth, guess in zip(y, pred)
    ]


def attack_metrics(
    y: np.ndarray, pred: np.ndarray, coarse_out: np.ndarray, policy: str
) -> Dict:
    correct_coarse = coarse_out == fine_to_coarse(y, policy)
    errors = grid_errors(y, pred)
    result = {
        "blocks": int(len(y)),
        "coarse_correct_fraction": float(correct_coarse.mean()),
        "accuracy": float(accuracy_score(y, pred)),
        "balanced_accuracy_present_classes": balanced_present(y, pred),
        "macro_f1_present_classes": float(
            f1_score(y, pred, labels=np.unique(y), average="macro", zero_division=0)
        ),
        "median_grid_step_error": float(np.median(errors)),
        "p95_grid_step_error": float(np.quantile(errors, 0.95)),
    }
    if correct_coarse.any():
        result["conditional_balanced_accuracy_given_correct_coarse"] = balanced_present(
            y[correct_coarse], pred[correct_coarse]
        )
    return result


def paired_cluster_bootstrap(
    y: np.ndarray,
    attack_pred: np.ndarray,
    semantic_pred: np.ndarray,
    block_groups: Sequence[Dict],
    seed: int,
    repetitions: int,
) -> Dict:
    """Bootstrap the paired BA advantage by independent test-capture file.

    Frames from one capture file are correlated.  Resampling individual blocks
    would therefore produce spuriously narrow intervals, so the complete file
    is the bootstrap cluster and attack/prior predictions share every draw.
    """

    clusters: "OrderedDict[str, List[int]]" = OrderedDict()
    for idx, group in enumerate(block_groups):
        clusters.setdefault(group["path"], []).append(idx)
    keys = list(clusters)
    rng = np.random.default_rng(seed)
    attack_values: List[float] = []
    semantic_values: List[float] = []
    advantages: List[float] = []
    for _ in range(repetitions):
        sampled_keys = rng.choice(keys, size=len(keys), replace=True)
        indices = np.concatenate(
            [np.asarray(clusters[str(key)], dtype=np.int64) for key in sampled_keys]
        )
        attack_value = balanced_present(y[indices], attack_pred[indices])
        semantic_value = balanced_present(y[indices], semantic_pred[indices])
        attack_values.append(attack_value)
        semantic_values.append(semantic_value)
        advantages.append(attack_value - semantic_value)

    def interval(values: Sequence[float]) -> Dict:
        array = np.asarray(values, dtype=np.float64)
        return {
            "median": float(np.median(array)),
            "ci95_low": float(np.quantile(array, 0.025)),
            "ci95_high": float(np.quantile(array, 0.975)),
        }

    return {
        "method": "paired nonparametric bootstrap over independent test-capture files",
        "clusters": len(keys),
        "repetitions": repetitions,
        "attack_balanced_accuracy": interval(attack_values),
        "semantic_prior_balanced_accuracy": interval(semantic_values),
        "attack_balanced_accuracy_draws": attack_values,
        "semantic_prior_balanced_accuracy_draws": semantic_values,
        "advantage": {
            **interval(advantages),
            "fraction_above_zero": float(np.mean(np.asarray(advantages) > 0.0)),
        },
    }


def evaluate_view_q(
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
    policy: str,
    seed: int,
    bootstrap_repetitions: int,
) -> Dict:
    coarse_classes = policy_classes(policy)
    x_train, y_train, c_train, _ = aggregate_blocks(
        train_view, train_y, train_groups, q, coarse_classes
    )
    x_val, y_val, c_val, _ = aggregate_blocks(
        val_view, val_y, val_groups, q, coarse_classes
    )
    x_test, y_test, c_test, test_block_groups = aggregate_blocks(
        test_view, test_y, test_groups, q, coarse_classes
    )

    priors = region_priors(x_train, y_train, c_train, policy)
    semantic_pred = np.asarray([priors[int(region)] for region in c_test], dtype=np.int64)
    semantic = attack_metrics(y_test, semantic_pred, c_test, policy)

    validation_scores: Dict[str, float] = {}
    fitted: Dict[str, Tuple[Dict[int, object], Dict[int, int]]] = {}
    for name, factory in model_factories(seed).items():
        models, model_priors = fit_region_models(factory, x_train, y_train, c_train, policy)
        pred_val = region_predict(models, model_priors, x_val, c_val)
        validation_scores[name] = balanced_present(y_val, pred_val)
        fitted[name] = (models, model_priors)
    selected = max(validation_scores, key=validation_scores.get)
    models, model_priors = fitted[selected]
    pred_test = region_predict(models, model_priors, x_test, c_test)
    attack = attack_metrics(y_test, pred_test, c_test, policy)
    attack["attack_advantage_over_semantic_prior_balanced_accuracy"] = (
        attack["balanced_accuracy_present_classes"]
        - semantic["balanced_accuracy_present_classes"]
    )
    bootstrap = paired_cluster_bootstrap(
        y_test,
        pred_test,
        semantic_pred,
        test_block_groups,
        seed=seed + q * 1009,
        repetitions=bootstrap_repetitions,
    )
    return {
        "q": q,
        "train_blocks": int(len(y_train)),
        "validation_blocks": int(len(y_val)),
        "selected_attacker": selected,
        "validation_balanced_accuracy_by_attacker": validation_scores,
        "semantic_prior": semantic,
        "attack": attack,
        "cluster_bootstrap": bootstrap,
    }


def run_bandwidth(
    files: Sequence[BFMFile],
    bandwidth: int,
    policy: str,
    limit: int,
    seed: int,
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
    train = collect(loc, "grid", limit, seed, bins, feature_mode, (1, 2, 3))
    coarse_val = collect(loc, "grid", max(64, limit // 2), seed, bins, feature_mode, (4,))
    attack_train = collect(loc, "grid", limit, seed, bins, feature_mode, (4,))
    attack_val = collect(loc, "grid", limit, seed, bins, feature_mode, (5,))
    test = collect(independent, "grid", 100000, seed, bins, feature_mode)
    x_train, y_train_fine, _ = train
    x_coarse_val, y_coarse_val_fine, g_coarse_val = coarse_val
    x_attack_train, y_attack_train, g_attack_train = attack_train
    x_attack_val, y_attack_val, g_attack_val = attack_val
    x_test, y_test, g_test = test
    x_train, x_coarse_val, x_attack_train, x_attack_val, x_test = channel_standardize(
        x_train, x_coarse_val, x_attack_train, x_attack_val, x_test
    )
    y_train = fine_to_coarse(y_train_fine, policy)
    y_coarse_val = fine_to_coarse(y_coarse_val_fine, policy)
    coarse_classes = policy_classes(policy)
    model, history, best_epoch = train_model(
        x_train, y_train, x_coarse_val, y_coarse_val, coarse_classes,
        epochs, patience, batch_size, seed,
    )
    system_profile = benchmark_model(model, x_test, bandwidth, bins)
    coarse_test_hard, test_onehot, test_probs, test_repr = released_views(model, x_test, batch_size)
    coarse_val_hard, _, _, _ = released_views(model, x_coarse_val, batch_size)
    train_hard, train_onehot, train_probs, train_repr = released_views(
        model, x_attack_train, batch_size
    )
    val_hard, val_onehot, val_probs, val_repr = released_views(model, x_attack_val, batch_size)

    coarse_test_truth = fine_to_coarse(y_test, policy)
    coarse_validation_truth = fine_to_coarse(y_coarse_val_fine, policy)
    result: Dict = {
        "protocol": (
            "coarse model: subpositions 1-3 train, 4 validation; attacker: model outputs on "
            "4 train, 5 validation; final test: separate test_* captures"
        ),
        "policy": policy,
        "feature": f"{feature_mode} complex BFM, {bins} bins",
        "coarse_model": f"{coarse_classes}-class 1D CNN",
        "best_epoch": best_epoch,
        "history": history,
        "system_profile": system_profile,
        "coarse_utility": {
            "validation_samples": int(len(y_coarse_val)),
            "validation_accuracy": float(accuracy_score(coarse_validation_truth, coarse_val_hard)),
            "validation_balanced_accuracy": balanced_present(coarse_validation_truth, coarse_val_hard),
            "test_samples": int(len(y_test)),
            "test_accuracy": float(accuracy_score(coarse_test_truth, coarse_test_hard)),
            "test_balanced_accuracy": balanced_present(coarse_test_truth, coarse_test_hard),
        },
        "release_views": {},
        "limits": [
            "q aggregates ordered non-overlapping frames, not calibrated seconds",
            "independent test captures cover only their recorded subset of the 25 grids",
            "raw BFM is evaluated separately as the forbidden oracle view",
        ],
    }
    # Prefix every view with the hard one-hot output. This lets block creation
    # infer exactly the authorized coarse region while preserving each view's
    # stated information content.
    bundles = {
        "hard": (train_onehot, val_onehot, test_onehot),
        "prob": (
            np.concatenate([train_onehot, train_probs], axis=1),
            np.concatenate([val_onehot, val_probs], axis=1),
            np.concatenate([test_onehot, test_probs], axis=1),
        ),
        "repr": (
            np.concatenate([train_onehot, train_repr], axis=1),
            np.concatenate([val_onehot, val_repr], axis=1),
            np.concatenate([test_onehot, test_repr], axis=1),
        ),
    }
    for view_name, (view_train, view_val, view_test) in bundles.items():
        print(f"  auditing {view_name}", flush=True)
        result["release_views"][view_name] = [
            evaluate_view_q(
                view_train, y_attack_train, g_attack_train,
                view_val, y_attack_val, g_attack_val,
                view_test, y_test, g_test,
                q, policy, seed, bootstrap_repetitions,
            )
            for q in query_budgets
        ]
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--material-root", type=Path, default=Path(__file__).resolve().parents[1] / "data")
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent / "results" / "coarse_leakage_metrics.json")
    parser.add_argument("--bandwidths", default="40,80")
    parser.add_argument(
        "--policy", choices=("row5", "col5", "row2", "col2", "block2"), default="row5"
    )
    parser.add_argument("--query-budgets", default="1,5,10,20,50")
    parser.add_argument("--limit-per-file", type=int, default=128)
    parser.add_argument("--bins", type=int, default=64)
    parser.add_argument("--feature-mode", choices=("rms_ri", "raw_ri"), default="raw_ri")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--seed", type=int, default=20260802)
    parser.add_argument("--bootstrap-repetitions", type=int, default=1000)
    args = parser.parse_args()

    torch.set_num_threads(max(1, min(8, torch.get_num_threads())))
    bandwidths = [int(value) for value in args.bandwidths.split(",") if value.strip()]
    files = discover_files(args.material_root, bandwidths)
    query_budgets = [int(value) for value in args.query_budgets.split(",") if value.strip()]
    output: Dict = {
        "seed": args.seed,
        "policy": args.policy,
        "query_budgets": query_budgets,
        "limit_per_file": args.limit_per_file,
        "experiments": {},
    }
    started = time.time()
    for bandwidth in bandwidths:
        print(f"running {bandwidth}MHz {args.policy} ...", flush=True)
        task_started = time.time()
        result = run_bandwidth(
            files, bandwidth, args.policy, args.limit_per_file, args.seed, args.bins,
            args.feature_mode, args.epochs, args.patience, args.batch_size, query_budgets,
            args.bootstrap_repetitions,
        )
        result["runtime_seconds"] = time.time() - task_started
        output["experiments"][f"{bandwidth}MHz"] = result
    output["runtime_seconds"] = time.time() - started
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {args.output}", flush=True)


if __name__ == "__main__":
    main()
