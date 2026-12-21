"""Strict-split nonlinear raw-BFM oracle experiments.

The models preserve both complex components and use held-out grids or captures.
"""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import random
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, top_k_accuracy_score
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from bfm_data import (
    BFMFile,
    DEVICE_ORDER,
    discover_files,
    grid_to_row_col,
    load_sampled_vectors,
)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)


def collect(
    items: Sequence[BFMFile],
    label_kind: str,
    limit_per_file: int,
    seed: int,
    bins: int,
    feature_mode: str,
    allowed_subpositions: Optional[Sequence[int]] = None,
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
            allowed_subpositions=allowed_subpositions,
        )
        if len(x) == 0:
            continue
        label = device_to_label[item.canonical_device] if label_kind == "device" else item.grid - 1
        xs.append(x.reshape(len(x), bins, 8))
        ys.append(np.full(len(x), label, dtype=np.int64))
        groups.extend(
            {"path": str(item.path), "device": item.canonical_device, "grid": item.grid}
            for _ in range(len(x))
        )
    if not xs:
        raise RuntimeError("No samples selected")
    return np.concatenate(xs), np.concatenate(ys), groups


class SmallBFMCNN(nn.Module):
    def __init__(self, classes: int) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(8, 24, kernel_size=5, padding=2),
            nn.BatchNorm1d(24),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(24, 48, kernel_size=5, padding=2),
            nn.BatchNorm1d(48),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(48, 64, kernel_size=3, padding=1),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(4),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 4, 96),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(96, classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Stored as (batch, subcarrier, real/imag x antenna).
        return self.classifier(self.features(x.transpose(1, 2)))

    def forward_views(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return logits and the deterministic pre-dropout 96-D representation."""

        encoded = self.features(x.transpose(1, 2))
        flattened = self.classifier[0](encoded)
        representation = self.classifier[2](self.classifier[1](flattened))
        logits = self.classifier[4](self.classifier[3](representation))
        return logits, representation


def channel_standardize(
    train: np.ndarray, *others: np.ndarray
) -> Tuple[np.ndarray, ...]:
    mean = train.mean(axis=(0, 1), keepdims=True)
    std = train.std(axis=(0, 1), keepdims=True)
    std = np.maximum(std, np.float32(1e-6))
    return tuple(((array - mean) / std).astype(np.float32) for array in (train, *others))


@torch.no_grad()
def predict(model: nn.Module, x: np.ndarray, batch_size: int) -> Tuple[np.ndarray, np.ndarray]:
    model.eval()
    loader = DataLoader(TensorDataset(torch.from_numpy(x)), batch_size=batch_size, shuffle=False)
    logits: List[np.ndarray] = []
    for (batch,) in loader:
        logits.append(model(batch).cpu().numpy())
    joined = np.concatenate(logits)
    shifted = joined - joined.max(axis=1, keepdims=True)
    probs = np.exp(shifted)
    probs /= probs.sum(axis=1, keepdims=True)
    return joined.argmax(axis=1), probs


def balanced_present(y: np.ndarray, pred: np.ndarray) -> float:
    labels = np.unique(y)
    return float(np.mean([np.mean(pred[y == label] == label) for label in labels]))


def evaluate(
    model: nn.Module,
    x: np.ndarray,
    y: np.ndarray,
    groups: Sequence[Dict],
    all_labels: Sequence[int],
    batch_size: int,
    location: bool,
) -> Dict:
    pred, probs = predict(model, x, batch_size)
    present = np.unique(y)
    result: Dict = {
        "samples": int(len(y)),
        "accuracy": float(accuracy_score(y, pred)),
        "balanced_accuracy_present_classes": balanced_present(y, pred),
        "macro_f1_present_classes": float(
            f1_score(y, pred, labels=present, average="macro", zero_division=0)
        ),
        "confusion_matrix_counts": confusion_matrix(y, pred, labels=all_labels).tolist(),
    }
    if probs.shape[1] > 3:
        result["top3_accuracy"] = float(
            top_k_accuracy_score(y, probs, k=3, labels=np.arange(probs.shape[1]))
        )
    result["per_device_accuracy"] = {
        device: float(np.mean(pred[[g["device"] == device for g in groups]] == y[[g["device"] == device for g in groups]]))
        for device in DEVICE_ORDER
        if any(g["device"] == device for g in groups)
    }
    per_file: Dict[str, Dict[str, int]] = {}
    for truth, guess, group in zip(y, pred, groups):
        counts = per_file.setdefault(group["path"], {"correct": 0, "total": 0})
        counts["correct"] += int(truth == guess)
        counts["total"] += 1
    result["per_file_accuracy"] = {
        path: counts["correct"] / counts["total"]
        for path, counts in sorted(per_file.items())
    }
    if location:
        errors = [
            float(
                np.linalg.norm(
                    np.asarray(grid_to_row_col(int(truth) + 1))
                    - np.asarray(grid_to_row_col(int(guess) + 1))
                )
            )
            for truth, guess in zip(y, pred)
        ]
        result.update(
            {
                "grid_error_assumption": "row-major 5x5 grid; one grid step treated as 1 m",
                "median_grid_step_error": float(np.median(errors)),
                "p90_grid_step_error": float(np.quantile(errors, 0.90)),
                "p95_grid_step_error": float(np.quantile(errors, 0.95)),
            }
        )
    return result


def train_model(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    classes: int,
    epochs: int,
    patience: int,
    batch_size: int,
    seed: int,
) -> Tuple[nn.Module, List[Dict], int]:
    seed_everything(seed)
    model = SmallBFMCNN(classes)
    counts = np.bincount(y_train, minlength=classes).astype(np.float32)
    weights = len(y_train) / np.maximum(counts, 1.0) / classes
    criterion = nn.CrossEntropyLoss(weight=torch.from_numpy(weights))
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    generator = torch.Generator().manual_seed(seed)
    loader = DataLoader(
        TensorDataset(torch.from_numpy(x_train), torch.from_numpy(y_train)),
        batch_size=batch_size,
        shuffle=True,
        generator=generator,
        num_workers=0,
    )
    best_score = -1.0
    best_epoch = 0
    best_state = copy.deepcopy(model.state_dict())
    history: List[Dict] = []
    stale = 0
    for epoch in range(1, epochs + 1):
        model.train()
        loss_sum = 0.0
        for batch_x, batch_y in loader:
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(batch_x), batch_y)
            loss.backward()
            optimizer.step()
            loss_sum += float(loss.detach()) * len(batch_y)
        val_pred, _ = predict(model, x_val, batch_size)
        val_bal = balanced_present(y_val, val_pred)
        history.append(
            {"epoch": epoch, "train_loss": loss_sum / len(y_train), "val_balanced_accuracy": val_bal}
        )
        print(f"  epoch {epoch:02d}: loss={loss_sum / len(y_train):.4f}, val_bal={val_bal:.4f}", flush=True)
        if val_bal > best_score + 1e-6:
            best_score = val_bal
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            stale = 0
        else:
            stale += 1
            if stale >= patience:
                break
    model.load_state_dict(best_state)
    return model, history, best_epoch


def build_splits(
    files: Sequence[BFMFile],
    task: str,
    limit: int,
    seed: int,
    bins: int,
    feature_mode: str,
) -> Tuple[np.ndarray, np.ndarray, List[Dict], np.ndarray, np.ndarray, List[Dict], np.ndarray, np.ndarray, List[Dict], int, bool, str]:
    bandwidth = int(task[-2:])
    loc = [item for item in files if item.bandwidth_mhz == bandwidth and item.kind == "loc"]
    if task.startswith("identity"):
        train_items = [item for item in loc if 1 <= item.grid <= 15]
        val_items = [item for item in loc if 16 <= item.grid <= 20]
        test_items = [item for item in loc if 21 <= item.grid <= 25]
        train = collect(train_items, "device", limit, seed, bins, feature_mode)
        val = collect(val_items, "device", limit, seed, bins, feature_mode)
        test = collect(test_items, "device", limit, seed, bins, feature_mode)
        protocol = "grids 1-15 train, 16-20 validation, 21-25 test"
        return (*train, *val, *test, 3, False, protocol)

    independent = [
        item for item in files if item.bandwidth_mhz == bandwidth and item.kind == "test"
    ]
    train = collect(loc, "grid", limit, seed, bins, feature_mode, (1, 2, 3, 4))
    val = collect(loc, "grid", max(32, limit // 2), seed, bins, feature_mode, (5,))
    test = collect(independent, "grid", 100000, seed, bins, feature_mode)
    protocol = "Loc subpositions 1-4 train, subposition 5 validation; separate test_* captures test"
    return (*train, *val, *test, 25, True, protocol)


def run_task(
    files: Sequence[BFMFile],
    task: str,
    limit: int,
    seed: int,
    bins: int,
    feature_mode: str,
    epochs: int,
    patience: int,
    batch_size: int,
) -> Dict:
    (
        x_train, y_train, _g_train,
        x_val, y_val, g_val,
        x_test, y_test, g_test,
        classes, is_location, protocol,
    ) = build_splits(files, task, limit, seed, bins, feature_mode)
    x_train, x_val, x_test = channel_standardize(x_train, x_val, x_test)
    model, history, best_epoch = train_model(
        x_train, y_train, x_val, y_val, classes, epochs, patience, batch_size, seed
    )
    labels = list(range(classes))
    return {
        "protocol": protocol,
        "feature": f"{feature_mode} complex BFM, {bins} normalized-axis bins; train-derived channel standardization",
        "model": "3-layer 1D CNN; validation early stopping",
        "train_samples": int(len(y_train)),
        "validation_samples": int(len(y_val)),
        "test_samples": int(len(y_test)),
        "best_epoch": best_epoch,
        "history": history,
        "validation": evaluate(model, x_val, y_val, g_val, labels, batch_size, is_location),
        "test": evaluate(model, x_test, y_test, g_test, labels, batch_size, is_location),
        "interpretation_limit": (
            "Independent tests cover only the grids present in test_* files."
            if is_location
            else "Device remains confounded with capture date/session; this measures collection-source distinguishability."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--material-root", type=Path, default=Path(__file__).resolve().parents[1] / "data")
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent / "results" / "cnn_oracle_metrics.json")
    parser.add_argument("--tasks", default="identity40,identity80,location40,location80")
    parser.add_argument("--limit-per-file", type=int, default=128)
    parser.add_argument("--bins", type=int, default=64)
    parser.add_argument("--feature-mode", choices=("rms_ri", "raw_ri"), default="raw_ri")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--seed", type=int, default=20260802)
    args = parser.parse_args()

    torch.set_num_threads(max(1, min(8, torch.get_num_threads())))
    selected = [value.strip() for value in args.tasks.split(",") if value.strip()]
    allowed = {"identity40", "identity80", "location40", "location80"}
    unknown = set(selected) - allowed
    if unknown:
        raise ValueError(f"Unknown tasks: {sorted(unknown)}")
    files = discover_files(args.material_root, {int(t[-2:]) for t in selected})
    output: Dict = {
        "seed": args.seed,
        "limit_per_file": args.limit_per_file,
        "bins": args.bins,
        "feature_mode": args.feature_mode,
        "torch_version": torch.__version__,
        "device": "cpu",
        "experiments": {},
    }
    started = time.time()
    for task in selected:
        task_started = time.time()
        print(f"running {task} ...", flush=True)
        result = run_task(
            files, task, args.limit_per_file, args.seed, args.bins, args.feature_mode,
            args.epochs, args.patience, args.batch_size,
        )
        result["runtime_seconds"] = time.time() - task_started
        output["experiments"][task] = result
        print(
            f"finished {task}: test_acc={result['test']['accuracy']:.4f}, "
            f"test_bal={result['test']['balanced_accuracy_present_classes']:.4f}",
            flush=True,
        )
    output["runtime_seconds"] = time.time() - started
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {args.output}", flush=True)


if __name__ == "__main__":
    main()
