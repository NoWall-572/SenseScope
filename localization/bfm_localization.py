from __future__ import annotations

import csv
from safetensors.torch import load_file
import random
import re
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from bfm_data import discover_files, load_records


DEVICE_NAME_TO_CLASS = {"75": 0, "2A": 1, "08": 1, "C4": 2, "1C": 2}
EXPECTED_DEVICES = {"40": ("2A", "75", "C4"), "80": ("08", "1C", "75")}
SUBCARRIERS = {"40": 122, "80": 250}
NUM_LOCATIONS = 25


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True


def parse_location_id(path: Path) -> int:
    match = re.search(r"_(?:Loc|test)_0?(\d+)\.npz$", path.name)
    if not match:
        raise ValueError(f"Cannot parse location id from: {path}")
    location = int(match.group(1))
    if not 1 <= location <= NUM_LOCATIONS:
        raise ValueError(f"Location id must be in [1, 25], got {location}: {path}")
    return location - 1


def feature_to_tensor(feature: np.ndarray, target_subcarriers: int) -> np.ndarray:
    feature = np.asarray(feature)
    if feature.ndim != 2:
        raise ValueError(f"Expected a 2-D complex BFM array, got shape {feature.shape}")
    if feature.shape[1] != 4:
        raise ValueError(f"Expected four spatial streams, got shape {feature.shape}")
    if feature.shape[0] > target_subcarriers:
        feature = feature[:target_subcarriers, :]
    elif feature.shape[0] < target_subcarriers:
        pad_shape = (target_subcarriers - feature.shape[0], feature.shape[1])
        feature = np.concatenate([feature, np.zeros(pad_shape, dtype=feature.dtype)], axis=0)
    x = np.stack([np.real(feature), np.imag(feature)], axis=0).astype(np.float32)
    return (x - float(x.mean())) / (float(x.std()) + 1e-6)


def _new_split() -> dict[str, list]:
    return {"x": [], "location": [], "device": [], "device_name": []}


def _load_records(path: Path, max_samples: int, rng: np.random.Generator) -> tuple[list, np.ndarray]:
    records = load_records(path)
    indices = rng.permutation(len(records))
    if max_samples > 0:
        indices = indices[: min(max_samples, len(indices))]
    return records, indices


def _append_samples(
    destination: dict[str, list],
    records: list,
    indices: np.ndarray,
    path: Path,
    device_name: str,
    target_subcarriers: int,
) -> None:
    location = parse_location_id(path)
    device_class = DEVICE_NAME_TO_CLASS[device_name]
    for index in indices:
        record = records[int(index)]
        if not isinstance(record, dict) or "features" not in record:
            raise ValueError(f"Each frame record must contain a 'features' field: {path}")
        destination["x"].append(feature_to_tensor(record["features"], target_subcarriers))
        destination["location"].append(location)
        destination["device"].append(device_class)
        destination["device_name"].append(device_name)


def _finalize(split: dict[str, list]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if not split["x"]:
        raise ValueError("An empty data split was produced. Check the dataset path and filenames.")
    return (
        np.stack(split["x"]).astype(np.float32),
        np.asarray(split["location"], dtype=np.int64),
        np.asarray(split["device"], dtype=np.int64),
        np.asarray(split["device_name"]),
    )


def load_protocol_splits(
    data_root: Path,
    bandwidth: str,
    max_samples_per_file: int = 800,
    max_test_samples_per_file: int = 0,
    self_test_fraction: float = 0.10,
    seed: int = 42,
) -> dict:
    """Load the exact train/evaluation split used by the delivered checkpoints."""
    if bandwidth not in EXPECTED_DEVICES:
        raise ValueError("bandwidth must be '40' or '80'")
    if not 0.0 < self_test_fraction < 1.0:
        raise ValueError("self_test_fraction must be between 0 and 1")

    discover_files(data_root, [int(bandwidth)])
    dataset_dir = data_root / f"bfm_dataset_{bandwidth}MHz"
    if not dataset_dir.is_dir():
        raise FileNotFoundError(f"Dataset directory does not exist: {dataset_dir}")

    rng = np.random.default_rng(seed)
    target_subcarriers = SUBCARRIERS[bandwidth]
    global_train = _new_split()
    by_target = {}
    split_manifest = []

    for device_name in EXPECTED_DEVICES[bandwidth]:
        device_dir = dataset_dir / device_name
        if not device_dir.is_dir():
            raise FileNotFoundError(f"Expected device directory does not exist: {device_dir}")
        target_train = _new_split()
        target_eval = _new_split()
        location_files = sorted(device_dir.glob("*_Loc_*.npz"))
        test_by_location = {
            parse_location_id(path): path for path in sorted(device_dir.glob("*_test_*.npz"))
        }
        if not location_files:
            raise FileNotFoundError(f"No *_Loc_*.npz files found in: {device_dir}")

        for location_path in location_files:
            location = parse_location_id(location_path)
            records, indices = _load_records(location_path, max_samples_per_file, rng)
            if location in test_by_location:
                train_indices = indices
                test_path = test_by_location[location]
                test_records, test_indices = _load_records(test_path, max_test_samples_per_file, rng)
                _append_samples(
                    target_eval,
                    test_records,
                    test_indices,
                    test_path,
                    device_name,
                    target_subcarriers,
                )
                evaluation_source = "independent_test_file"
                evaluation_count = len(test_indices)
            else:
                evaluation_count = max(1, int(len(indices) * self_test_fraction))
                train_indices = indices[evaluation_count:]
                _append_samples(
                    target_eval,
                    records,
                    indices[:evaluation_count],
                    location_path,
                    device_name,
                    target_subcarriers,
                )
                evaluation_source = "self_10pct_holdout"

            _append_samples(
                global_train,
                records,
                train_indices,
                location_path,
                device_name,
                target_subcarriers,
            )
            _append_samples(
                target_train,
                records,
                train_indices,
                location_path,
                device_name,
                target_subcarriers,
            )
            split_manifest.append(
                {
                    "bandwidth_mhz": bandwidth,
                    "device": device_name,
                    "grid": location + 1,
                    "evaluation_source": evaluation_source,
                    "train_count": int(len(train_indices)),
                    "evaluation_count": int(evaluation_count),
                }
            )
        by_target[device_name] = {
            "train": _finalize(target_train),
            "evaluation": _finalize(target_eval),
        }

    all_evaluation = _new_split()
    for target_payload in by_target.values():
        x, location, device, names = target_payload["evaluation"]
        all_evaluation["x"].extend(list(x))
        all_evaluation["location"].extend(list(location))
        all_evaluation["device"].extend(list(device))
        all_evaluation["device_name"].extend(list(names))

    return {
        "global_train": _finalize(global_train),
        "all_evaluation": _finalize(all_evaluation),
        "by_target": by_target,
        "split_manifest": split_manifest,
    }


class WiFiLocNet(nn.Module):
    """25-grid localization network used by all delivered checkpoints."""

    def __init__(self, num_classes: int = NUM_LOCATIONS):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(2, 32, kernel_size=3, padding=1),
            nn.InstanceNorm2d(32, affine=True),
            nn.ReLU(),
            nn.MaxPool2d((2, 2)),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d((2, 2)),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((4, 4)),
        )
        self.classifier = nn.Sequential(
            nn.Linear(128 * 4 * 4, 256),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(256, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        encoded = self.features(x).view(x.size(0), -1)
        return self.classifier(encoded)


def make_loader(
    x: np.ndarray,
    y: np.ndarray,
    batch_size: int,
    shuffle: bool,
) -> DataLoader:
    return DataLoader(
        TensorDataset(torch.from_numpy(x), torch.from_numpy(y)),
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
    )


def select_calibration_indices(
    locations: np.ndarray,
    fraction: float,
    seed: int,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    selected = []
    for location in range(NUM_LOCATIONS):
        indices = np.flatnonzero(locations == location)
        if len(indices) == 0:
            continue
        indices = rng.permutation(indices)
        selected.extend(indices[: max(1, int(len(indices) * fraction))].tolist())
    return np.asarray(selected, dtype=np.int64)


def train_model(
    model: WiFiLocNet,
    x: np.ndarray,
    y: np.ndarray,
    epochs: int,
    learning_rate: float,
    weight_decay: float,
    batch_size: int,
    device: torch.device,
    log_prefix: str,
) -> WiFiLocNet:
    model = model.to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), learning_rate, weight_decay=weight_decay
    )
    loader = make_loader(x, y, batch_size, shuffle=True)
    for epoch in range(1, epochs + 1):
        model.train()
        correct = 0
        total = 0
        for features, labels in loader:
            features = features.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            logits = model(features)
            loss = F.cross_entropy(logits, labels)
            loss.backward()
            optimizer.step()
            correct += int((logits.argmax(dim=1) == labels).sum().item())
            total += int(labels.numel())
        print(f"[{log_prefix} {epoch:02d}/{epochs}] train_accuracy={correct / total:.4f}")
    return model


@torch.no_grad()
def evaluate_model(
    model: WiFiLocNet,
    x: np.ndarray,
    y: np.ndarray,
    batch_size: int,
    device: torch.device,
    independent: np.ndarray | None = None,
) -> dict:
    model.eval()
    predictions = []
    total_loss = 0.0
    for features, labels in make_loader(x, y, batch_size, shuffle=False):
        features = features.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        logits = model(features)
        total_loss += float(F.cross_entropy(logits, labels).item() * labels.numel())
        predictions.append(logits.argmax(dim=1).cpu().numpy())
    prediction = np.concatenate(predictions)
    matrix = np.zeros((NUM_LOCATIONS, NUM_LOCATIONS), dtype=np.int64)
    for truth, predicted in zip(y, prediction):
        matrix[int(truth), int(predicted)] += 1
    present = matrix.sum(axis=1) > 0
    result = {
        "balanced_accuracy": float((np.diag(matrix)[present] / matrix.sum(axis=1)[present]).mean()),
        "loss": total_loss / len(y),
        "accuracy": float(np.mean(prediction == y)),
        "sample_count": int(len(y)),
        "confusion_matrix": matrix.tolist(),
    }
    if independent is not None:
        for key, mask in (("independent", independent), ("within_file", ~independent)):
            result[key + "_samples"] = int(mask.sum())
            result[key + "_accuracy"] = float((prediction[mask] == y[mask]).mean()) if mask.any() else None
    return result


def load_checkpoint(path: Path, device: torch.device) -> WiFiLocNet:
    model = WiFiLocNet().to(device)
    state = load_file(str(path), device=str(device))
    model.load_state_dict(state, strict=True)
    model.eval()
    return model


def save_confusion_figure(path: Path, matrix: list[list[int]], title: str) -> None:
    values = np.asarray(matrix, dtype=np.float64)
    row_sum = values.sum(axis=1, keepdims=True)
    normalized = np.divide(values, row_sum, out=np.zeros_like(values), where=row_sum > 0)
    figure, axis = plt.subplots(figsize=(7, 6))
    image = axis.imshow(normalized, cmap="viridis", vmin=0, vmax=1)
    axis.set_title(title)
    axis.set_xlabel("Predicted grid")
    axis.set_ylabel("True grid")
    ticks = np.arange(NUM_LOCATIONS)
    axis.set_xticks(ticks[::2], labels=[str(index + 1) for index in ticks[::2]])
    axis.set_yticks(ticks[::2], labels=[str(index + 1) for index in ticks[::2]])
    figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=220)
    plt.close(figure)


def write_csv(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
