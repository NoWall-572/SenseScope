"""Within-band representation learning, target calibration and frozen-feature probes."""

from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import save_file
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

BAND_DEVICES = {"40MHz": ["75", "2A", "C4"], "80MHz": ["75", "08", "1C"]}


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True


def csi_to_tensor(feature: np.ndarray) -> np.ndarray:
    x = np.stack((np.real(feature), np.imag(feature)), axis=0).astype(np.float32)
    return (x - float(x.mean())) / (float(x.std()) + 1e-6)


class WiFiLocNet(nn.Module):
    def __init__(self, num_classes: int = 25):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(2, 32, 3, padding=1),
            nn.InstanceNorm2d(32, affine=True),
            nn.ReLU(),
            nn.MaxPool2d((2, 2)),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d((2, 2)),
            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((4, 4)),
        )
        self.classifier = nn.Sequential(
            nn.Linear(2048, 256),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(256, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x).flatten(1))

    def hidden(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        conv = self.features(x).flatten(1)
        hidden = self.classifier[1](self.classifier[0](conv))
        return conv, hidden


def loader(x, y, batch_size: int, shuffle: bool) -> DataLoader:
    return DataLoader(
        TensorDataset(torch.from_numpy(x), torch.from_numpy(y)),
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
    )


def run_settings(smoke: bool) -> dict:
    if smoke:
        return {
            "global_epochs": 1,
            "global_adversarial_epochs": 1,
            "finetune_epochs": 1,
            "finetune_adversarial_epochs": 1,
            "reference_per_device": 100,
            "attack_epochs": 1,
            "attack_cap_per_grid": 10,
            "max_frames": 6000,
        }
    return {
        "global_epochs": 40,
        "global_adversarial_epochs": 15,
        "finetune_epochs": 30,
        "finetune_adversarial_epochs": 20,
        "reference_per_device": 20000,
        "attack_epochs": 50,
        "attack_cap_per_grid": 500,
        "max_frames": 0,
    }


@torch.no_grad()
def location_metrics(model, arrays, device: torch.device) -> dict:
    x, labels, _, _ = arrays
    pred, truth = [], []
    model.eval()
    for xb, yb in loader(x, labels, 512, False):
        pred.append(model(xb.to(device)).argmax(1).cpu().numpy())
        truth.append(yb.numpy())
    pred = np.concatenate(pred)
    truth = np.concatenate(truth)
    recalls = []
    for cls in range(25):
        mask = truth == cls
        recalls.append(float((pred[mask] == cls).mean()) if mask.any() else np.nan)
    return {
        "overall_accuracy": float((pred == truth).mean()),
        "macro_accuracy": float(np.nanmean(recalls)),
        "per_grid_recall": recalls,
        "num_frames": len(truth),
    }


def train_baseline(
    train_arrays, validation_arrays, seed: int, device: torch.device, epochs: int = 40
) -> WiFiLocNet:
    set_seed(seed)
    model = WiFiLocNet().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    best, best_state, stale = -1.0, None, 0
    x, labels, _, _ = train_arrays
    for _ in range(epochs):
        model.train()
        for xb, yb in loader(x, labels, 256, True):
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(xb.to(device)), yb.to(device))
            loss.backward()
            optimizer.step()
        score = location_metrics(model, validation_arrays, device)["macro_accuracy"]
        if score > best:
            best, stale = score, 0
            best_state = {
                k: v.detach().cpu().clone() for k, v in model.state_dict().items()
            }
        else:
            stale += 1
            if stale >= 7:
                break
    model.load_state_dict(best_state)
    return model


def subset_device(arrays, device_id: int):
    indices = np.flatnonzero(arrays[2] == device_id)
    return tuple(array[indices] for array in arrays)


def clone_model(model: WiFiLocNet, device: torch.device) -> WiFiLocNet:
    copied = WiFiLocNet().to(device)
    copied.load_state_dict(
        {key: value.detach().clone() for key, value in model.state_dict().items()}
    )
    return copied


def make_reference(arrays, per_device: int, seed: int):
    rng = np.random.default_rng(seed)
    selected = []
    for device_id in range(3):
        indices = np.flatnonzero(arrays[2] == device_id)
        take = min(len(indices), per_device) if per_device > 0 else len(indices)
        selected.extend(rng.permutation(indices)[:take].tolist())
    selected = np.asarray(rng.permutation(selected), dtype=np.int64)
    return tuple(array[selected] for array in arrays)


class ConditionalDeviceHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(281, 128),
            nn.ReLU(),
            nn.Dropout(0.25),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 3),
        )

    def forward(self, hidden: torch.Tensor, locations: torch.Tensor) -> torch.Tensor:
        return self.net(
            torch.cat((hidden, F.one_hot(locations, 25).to(hidden.dtype)), dim=1)
        )


def moment_loss(
    hidden: torch.Tensor, locations: torch.Tensor, devices: torch.Tensor
) -> torch.Tensor:
    losses = []
    for location in locations.unique():
        means = []
        for device_id in range(3):
            z = hidden[(locations == location) & (devices == device_id)]
            if len(z):
                means.append(z.mean(0))
        for first in range(len(means)):
            for second in range(first + 1, len(means)):
                losses.append(F.mse_loss(means[first], means[second]))
    return torch.stack(losses).mean() if losses else hidden.new_zeros(())


def global_moment_loss(hidden: torch.Tensor, devices: torch.Tensor) -> torch.Tensor:
    means, stds = [], []
    for device_id in range(3):
        z = hidden[devices == device_id]
        if len(z):
            means.append(z.mean(0))
            stds.append(z.var(0, unbiased=False).add(1e-5).sqrt())
    losses = []
    for first in range(len(means)):
        for second in range(first + 1, len(means)):
            losses.extend(
                (
                    F.mse_loss(means[first], means[second]),
                    F.mse_loss(stds[first], stds[second]),
                )
            )
    return torch.stack(losses).mean() if losses else hidden.new_zeros(())


def compactness_loss(hidden: torch.Tensor, locations: torch.Tensor) -> torch.Tensor:
    losses = []
    for location in locations.unique():
        z = hidden[locations == location]
        if len(z) > 1:
            losses.append(F.mse_loss(z, z.mean(0, keepdim=True).expand_as(z)))
    return torch.stack(losses).mean() if losses else hidden.new_zeros(())


def uniform_loss(logits: torch.Tensor) -> torch.Tensor:
    return -F.log_softmax(logits, dim=1).mean()


def triple_loader(arrays, batch_size: int, shuffle: bool):
    x, loc, dev, _ = arrays
    return DataLoader(
        TensorDataset(
            torch.from_numpy(x), torch.from_numpy(loc), torch.from_numpy(dev)
        ),
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
    )


def cycle(iterator, data_loader):
    try:
        return next(iterator), iterator
    except StopIteration:
        iterator = iter(data_loader)
        return next(iterator), iterator


def train_adversarial_global(
    base: WiFiLocNet,
    train_arrays,
    validation_arrays,
    attack_auxiliary,
    seed: int,
    device: torch.device,
    epochs: int = 15,
    reference_per_device: int = 20000,
    privacy_weight: float = 3.0,
    conditional_moment_weight: float = 2.0,
    location_tolerance: float = 0.02,
) -> WiFiLocNet:
    set_seed(seed)
    model = clone_model(base, device)
    head = ConditionalDeviceHead().to(device)
    model_optimizer = torch.optim.AdamW(model.parameters(), lr=3e-5, weight_decay=1e-4)
    head_optimizer = torch.optim.AdamW(head.parameters(), lr=1e-3, weight_decay=1e-4)
    reference = make_reference(train_arrays, reference_per_device, seed)
    data_loader = triple_loader(reference, 256, True)
    baseline_location = location_metrics(base, validation_arrays, device)[
        "macro_accuracy"
    ]
    best_privacy, best_state, stale = float("inf"), None, 0
    fallback_objective, fallback_state = float("inf"), None
    for _ in range(epochs):
        model.train()
        for xb, loc, dev in data_loader:
            xb, loc, dev = xb.to(device), loc.to(device), dev.to(device)
            model.eval()
            head.train()
            for _ in range(5):
                head_optimizer.zero_grad(set_to_none=True)
                with torch.no_grad():
                    _, hidden = model.hidden(xb)
                head_loss = F.cross_entropy(head(hidden.detach(), loc), dev)
                head_loss.backward()
                head_optimizer.step()
            model.train()
            head.eval()
            for parameter in head.parameters():
                parameter.requires_grad_(False)
            model_optimizer.zero_grad(set_to_none=True)
            logits = model(xb)
            _, hidden = model.hidden(xb)
            privacy_logits = head(hidden, loc)
            loss = (
                F.cross_entropy(logits, loc)
                + privacy_weight * uniform_loss(privacy_logits)
                + 0.10 * global_moment_loss(hidden, dev)
                + conditional_moment_weight * moment_loss(hidden, loc, dev)
                + 0.20 * compactness_loss(hidden, loc)
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            model_optimizer.step()
            for parameter in head.parameters():
                parameter.requires_grad_(True)
        location_score = location_metrics(model, validation_arrays, device)[
            "macro_accuracy"
        ]
        privacy_score = validation_privacy_score(model, attack_auxiliary, seed, device)
        fallback = privacy_score + 10.0 * max(0.0, baseline_location - location_score)
        if fallback < fallback_objective:
            fallback_objective = fallback
            fallback_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }
        if (
            location_score >= baseline_location - location_tolerance
            and privacy_score < best_privacy
        ):
            best_privacy, stale = privacy_score, 0
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }
        else:
            stale += 1
            if stale >= 5:
                break
    if best_state is None:
        best_state = fallback_state
    model.load_state_dict(best_state)
    return model


def train_finetuned(
    base: WiFiLocNet,
    calibration_arrays,
    validation_arrays,
    seed: int,
    device: torch.device,
    epochs: int = 30,
) -> WiFiLocNet:
    set_seed(seed)
    model = clone_model(base, device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    x, labels, _, _ = calibration_arrays
    best, best_state, stale = -1.0, None, 0
    for _ in range(epochs):
        model.train()
        for xb, yb in loader(x, labels, 64, True):
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(xb.to(device)), yb.to(device))
            loss.backward()
            optimizer.step()
        score = location_metrics(model, validation_arrays, device)["macro_accuracy"]
        if score > best:
            best, stale = score, 0
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }
        else:
            stale += 1
            if stale >= 7:
                break
    model.load_state_dict(best_state)
    return model


def train_adversarial_finetuned(
    base: WiFiLocNet,
    calibration_arrays,
    reference_arrays,
    validation_arrays,
    attack_auxiliary,
    no_defense_validation: float,
    seed: int,
    device: torch.device,
    epochs: int = 20,
    reference_per_device: int = 20000,
    replay_weight: float = 0.75,
    conditional_moment_weight: float = 2.0,
    privacy_weight: float = 3.0,
    location_tolerance: float = 0.02,
) -> WiFiLocNet:
    set_seed(seed)
    model = clone_model(base, device)
    head = ConditionalDeviceHead().to(device)
    model_optimizer = torch.optim.AdamW(model.parameters(), lr=3e-5, weight_decay=1e-4)
    head_optimizer = torch.optim.AdamW(head.parameters(), lr=1e-3, weight_decay=1e-4)
    cal_x, cal_loc, _, _ = calibration_arrays
    cal_loader = loader(cal_x, cal_loc, 64, True)
    ref_loader = triple_loader(
        make_reference(reference_arrays, reference_per_device, seed), 64, True
    )
    best_privacy, best_state, stale = float("inf"), None, 0
    fallback_objective, fallback_state = float("inf"), None
    for _ in range(epochs):
        ref_iter = iter(ref_loader)
        model.train()
        for cal_xb, cal_yb in cal_loader:
            (ref_xb, ref_loc, ref_dev), ref_iter = cycle(ref_iter, ref_loader)
            ref_xb, ref_loc, ref_dev = (
                ref_xb.to(device),
                ref_loc.to(device),
                ref_dev.to(device),
            )
            cal_xb, cal_yb = cal_xb.to(device), cal_yb.to(device)
            model.eval()
            head.train()
            for _ in range(5):
                head_optimizer.zero_grad(set_to_none=True)
                with torch.no_grad():
                    _, ref_hidden = model.hidden(ref_xb)
                loss_head = F.cross_entropy(head(ref_hidden.detach(), ref_loc), ref_dev)
                loss_head.backward()
                head_optimizer.step()
            model.train()
            head.eval()
            for parameter in head.parameters():
                parameter.requires_grad_(False)
            model_optimizer.zero_grad(set_to_none=True)
            loc_loss = F.cross_entropy(model(cal_xb), cal_yb)
            replay_loss = F.cross_entropy(model(ref_xb), ref_loc)
            _, ref_hidden = model.hidden(ref_xb)
            privacy_loss = uniform_loss(head(ref_hidden, ref_loc))
            loss = (
                loc_loss
                + replay_weight * replay_loss
                + privacy_weight * privacy_loss
                + 0.10 * global_moment_loss(ref_hidden, ref_dev)
                + conditional_moment_weight * moment_loss(ref_hidden, ref_loc, ref_dev)
                + 0.20 * compactness_loss(ref_hidden, ref_loc)
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            model_optimizer.step()
            for parameter in head.parameters():
                parameter.requires_grad_(True)
        location_score = location_metrics(model, validation_arrays, device)[
            "macro_accuracy"
        ]
        privacy_score = validation_privacy_score(model, attack_auxiliary, seed, device)
        fallback = privacy_score + 10.0 * max(
            0.0, no_defense_validation - location_score
        )
        if fallback < fallback_objective:
            fallback_objective = fallback
            fallback_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }
        if (
            location_score >= no_defense_validation - location_tolerance
            and privacy_score < best_privacy
        ):
            best_privacy, stale = privacy_score, 0
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }
        else:
            stale += 1
            if stale >= 5:
                break
    if best_state is None:
        best_state = fallback_state
    model.load_state_dict(best_state)
    return model


def save_model(model: WiFiLocNet, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    save_file(model.state_dict(), str(path))


def train_seed(
    band: str, seed: int, data: dict, device: torch.device, seed_dir: Path, smoke: bool
):
    """Fit two global locators and two calibrations for each of three target devices."""
    settings = run_settings(smoke)
    seed_dir.mkdir(parents=True, exist_ok=False)
    metrics_path = seed_dir / "localization_metrics.json"
    print(f"[inband {band} seed={seed}] baseline")
    global_model = train_baseline(
        data["base_train"],
        data["localization_validation"],
        seed,
        device,
        settings["global_epochs"],
    )
    save_model(global_model, seed_dir / "global_only.safetensors")
    global_adv = train_adversarial_global(
        global_model,
        data["base_train"],
        data["localization_validation"],
        data["attacker_auxiliary"],
        seed,
        device,
        settings["global_adversarial_epochs"],
        settings["reference_per_device"],
    )
    save_model(global_adv, seed_dir / "global_adversarial.safetensors")
    metrics = {
        "raw_csi_attack": train_raw_csi_attack(
            data["attacker_auxiliary"],
            data["final_test"],
            seed,
            device,
            settings["attack_epochs"],
        ),
        "global_only": {
            "location": location_metrics(global_model, data["final_test"], device),
            "attack": run_posthoc_attack(
                global_model,
                data["attacker_auxiliary"],
                data["final_test"],
                seed,
                device,
                settings["attack_cap_per_grid"],
                settings["attack_epochs"],
            ),
        },
        "global_adversarial": {
            "location": location_metrics(global_adv, data["final_test"], device),
            "attack": run_posthoc_attack(
                global_adv,
                data["attacker_auxiliary"],
                data["final_test"],
                seed,
                device,
                settings["attack_cap_per_grid"],
                settings["attack_epochs"],
            ),
        },
        "targets": {},
    }
    for target_id, target in enumerate(BAND_DEVICES[band]):
        calibration = subset_device(data["calibration_pool"], target_id)
        validation = subset_device(data["localization_validation"], target_id)
        final_test = subset_device(data["final_test"], target_id)
        print(f"[inband {band} seed={seed}] target={target}")
        fine_tuned = train_finetuned(
            global_model,
            calibration,
            validation,
            seed,
            device,
            settings["finetune_epochs"],
        )
        no_defense_validation = location_metrics(fine_tuned, validation, device)[
            "macro_accuracy"
        ]
        adversarial = train_adversarial_finetuned(
            global_adv,
            calibration,
            data["base_train"],
            validation,
            data["attacker_auxiliary"],
            no_defense_validation,
            seed,
            device,
            settings["finetune_adversarial_epochs"],
            settings["reference_per_device"],
        )
        save_model(fine_tuned, seed_dir / f"fine_tuned_{target}.safetensors")
        save_model(
            adversarial, seed_dir / f"fine_tuned_adversarial_{target}.safetensors"
        )
        metrics["targets"][target] = {
            "fine_tuned": {
                "location": location_metrics(fine_tuned, final_test, device),
                "attack": run_posthoc_attack(
                    fine_tuned,
                    data["attacker_auxiliary"],
                    data["final_test"],
                    seed,
                    device,
                    settings["attack_cap_per_grid"],
                    settings["attack_epochs"],
                ),
            },
            "fine_tuned_adversarial": {
                "location": location_metrics(adversarial, final_test, device),
                "attack": run_posthoc_attack(
                    adversarial,
                    data["attacker_auxiliary"],
                    data["final_test"],
                    seed,
                    device,
                    settings["attack_cap_per_grid"],
                    settings["attack_epochs"],
                ),
            },
        }
    metrics_path.write_text(
        json.dumps(metrics, indent=2, allow_nan=False), encoding="utf-8"
    )
    return metrics


def balanced_grid_indices(arrays, cap_per_grid: int, seed: int) -> np.ndarray:
    _, loc, dev, _ = arrays
    rng = np.random.default_rng(seed)
    selected = []
    for grid in range(25):
        by_device = [
            np.flatnonzero((loc == grid) & (dev == device_id)) for device_id in range(3)
        ]
        count = min(len(indices) for indices in by_device)
        if count == 0:
            continue
        if cap_per_grid > 0:
            count = min(count, cap_per_grid)
        for indices in by_device:
            selected.extend(rng.permutation(indices)[:count].tolist())
    return np.asarray(rng.permutation(selected), dtype=np.int64)


def subset(arrays, indices: np.ndarray):
    return tuple(array[indices] for array in arrays)


@torch.no_grad()
def collect_features(model: WiFiLocNet, arrays, layer: str, device: torch.device):
    x, loc, dev, _ = arrays
    output, locations, devices = [], [], []
    model.eval()
    for batch_index, (xb, _) in enumerate(loader(x, dev, 512, False)):
        xb = xb.to(device)
        conv, hidden = model.hidden(xb)
        output.append((hidden if layer == "hidden" else conv).cpu().numpy())
        start = batch_index * 512
        end = start + len(xb)
        locations.append(loc[start:end])
        devices.append(dev[start:end])
    return (
        np.concatenate(output).astype(np.float32),
        np.concatenate(locations),
        np.concatenate(devices),
    )


class FeatureAttacker(nn.Module):
    def __init__(self, dimension: int, style: str, conditional: bool):
        super().__init__()
        dimension += 25 if conditional else 0
        self.conditional = conditional
        if style == "linear":
            self.net = nn.Linear(dimension, 3)
        elif style == "mlp":
            self.net = nn.Sequential(
                nn.Linear(dimension, 256),
                nn.ReLU(),
                nn.Dropout(0.25),
                nn.Linear(256, 128),
                nn.ReLU(),
                nn.Linear(128, 3),
            )
        else:
            self.net = nn.Sequential(
                nn.Linear(dimension, 512),
                nn.BatchNorm1d(512),
                nn.ReLU(),
                nn.Dropout(0.30),
                nn.Linear(512, 256),
                nn.ReLU(),
                nn.Dropout(0.20),
                nn.Linear(256, 128),
                nn.ReLU(),
                nn.Linear(128, 3),
            )

    def forward(
        self, x: torch.Tensor, locations: torch.Tensor | None = None
    ) -> torch.Tensor:
        if self.conditional:
            x = torch.cat((x, F.one_hot(locations, 25).to(x.dtype)), dim=1)
        return self.net(x)


class RawCSIAttacker(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(2, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d((2, 2)),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((4, 2)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 4 * 2, 128),
            nn.ReLU(),
            nn.Dropout(0.25),
            nn.Linear(128, 3),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


def split_attack_train_validation(labels: np.ndarray, locations: np.ndarray, seed: int):
    rng = np.random.default_rng(seed)
    train, validation = [], []
    for grid in range(25):
        for device_id in range(3):
            indices = rng.permutation(
                np.flatnonzero((locations == grid) & (labels == device_id))
            )
            boundary = max(1, int(len(indices) * 0.2))
            validation.extend(indices[:boundary])
            train.extend(indices[boundary:])
    return np.asarray(train, dtype=np.int64), np.asarray(validation, dtype=np.int64)


@torch.no_grad()
def attack_metrics(
    attacker, features, labels, locations, conditional: bool, device: torch.device
) -> dict:
    predictions = []
    data_loader = DataLoader(
        TensorDataset(
            torch.from_numpy(features),
            torch.from_numpy(labels),
            torch.from_numpy(locations),
        ),
        batch_size=512,
        shuffle=False,
    )
    attacker.eval()
    for xb, _, loc in data_loader:
        predictions.append(
            attacker(xb.to(device), loc.to(device) if conditional else None)
            .argmax(1)
            .cpu()
            .numpy()
        )
    pred = np.concatenate(predictions)
    recalls = []
    for device_id in range(3):
        mask = labels == device_id
        recalls.append(float((pred[mask] == device_id).mean()))
    return {
        "overall_accuracy": float((pred == labels).mean()),
        "balanced_accuracy": float(np.mean(recalls)),
        "per_device_recall": recalls,
        "num_frames": len(labels),
    }


def validation_privacy_score(
    model: WiFiLocNet, attack_auxiliary, seed: int, device: torch.device
) -> float:
    """Lightweight conditional attacker used only to choose an adversarial checkpoint."""
    indices = balanced_grid_indices(attack_auxiliary, 100, seed)
    arrays = subset(attack_auxiliary, indices)
    features, locations, labels = collect_features(model, arrays, "hidden", device)
    train_indices, validation_indices = split_attack_train_validation(
        labels, locations, seed
    )
    mean = features[train_indices].mean(0, keepdims=True)
    std = np.maximum(features[train_indices].std(0, keepdims=True), 1e-5)
    features = ((features - mean) / std).astype(np.float32)
    attacker = FeatureAttacker(features.shape[1], "linear", True).to(device)
    optimizer = torch.optim.AdamW(attacker.parameters(), lr=1e-3, weight_decay=1e-4)
    attacker.train()
    data_loader = DataLoader(
        TensorDataset(
            torch.from_numpy(features[train_indices]),
            torch.from_numpy(labels[train_indices]),
            torch.from_numpy(locations[train_indices]),
        ),
        batch_size=512,
        shuffle=True,
    )
    for xb, yb, loc in data_loader:
        optimizer.zero_grad(set_to_none=True)
        loss = F.cross_entropy(attacker(xb.to(device), loc.to(device)), yb.to(device))
        loss.backward()
        optimizer.step()
    return attack_metrics(
        attacker,
        features[validation_indices],
        labels[validation_indices],
        locations[validation_indices],
        True,
        device,
    )["balanced_accuracy"]


def train_feature_attacker(
    features,
    labels,
    locations,
    test_features,
    test_labels,
    test_locations,
    style: str,
    conditional: bool,
    seed: int,
    device: torch.device,
    epochs: int = 50,
) -> dict:
    train_indices, validation_indices = split_attack_train_validation(
        labels, locations, seed
    )
    mean = features[train_indices].mean(0, keepdims=True)
    std = np.maximum(features[train_indices].std(0, keepdims=True), 1e-5)
    features = ((features - mean) / std).astype(np.float32)
    test_features = ((test_features - mean) / std).astype(np.float32)
    attacker = FeatureAttacker(features.shape[1], style, conditional).to(device)
    optimizer = torch.optim.AdamW(attacker.parameters(), lr=1e-3, weight_decay=1e-4)
    best, best_state, stale = -1.0, None, 0
    for _ in range(epochs):
        attacker.train()
        data_loader = DataLoader(
            TensorDataset(
                torch.from_numpy(features[train_indices]),
                torch.from_numpy(labels[train_indices]),
                torch.from_numpy(locations[train_indices]),
            ),
            batch_size=512,
            shuffle=True,
        )
        for xb, yb, loc in data_loader:
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(
                attacker(xb.to(device), loc.to(device) if conditional else None),
                yb.to(device),
            )
            loss.backward()
            optimizer.step()
        score = attack_metrics(
            attacker,
            features[validation_indices],
            labels[validation_indices],
            locations[validation_indices],
            conditional,
            device,
        )["balanced_accuracy"]
        if score > best:
            best, stale = score, 0
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in attacker.state_dict().items()
            }
        else:
            stale += 1
            if stale >= 8:
                break
    attacker.load_state_dict(best_state)
    return attack_metrics(
        attacker, test_features, test_labels, test_locations, conditional, device
    )


@torch.no_grad()
def raw_attack_metrics(model: RawCSIAttacker, arrays, device: torch.device) -> dict:
    x, _, dev, _ = arrays
    predictions = []
    model.eval()
    for xb, _ in loader(x, dev, 512, False):
        predictions.append(model(xb.to(device)).argmax(1).cpu().numpy())
    pred = np.concatenate(predictions)
    recalls = []
    for device_id in range(3):
        mask = dev == device_id
        recalls.append(float((pred[mask] == device_id).mean()))
    return {
        "overall_accuracy": float((pred == dev).mean()),
        "balanced_accuracy": float(np.mean(recalls)),
        "per_device_recall": recalls,
        "num_frames": len(dev),
    }


def train_raw_csi_attack(
    attack_train, attack_test, seed: int, device: torch.device, epochs: int = 50
) -> dict:
    train_indices = balanced_grid_indices(attack_train, 500, seed)
    test_indices = balanced_grid_indices(attack_test, 0, seed + 1)
    train, test = subset(attack_train, train_indices), subset(attack_test, test_indices)
    _, locations, labels, _ = train
    train_part, validation_part = split_attack_train_validation(labels, locations, seed)
    model = RawCSIAttacker().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    best, best_state, stale = -1.0, None, 0
    for _ in range(epochs):
        model.train()
        for xb, yb in loader(train[0][train_part], labels[train_part], 256, True):
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(xb.to(device)), yb.to(device))
            loss.backward()
            optimizer.step()
        validation_arrays = (
            train[0][validation_part],
            train[1][validation_part],
            labels[validation_part],
            train[3][validation_part],
        )
        score = raw_attack_metrics(model, validation_arrays, device)[
            "balanced_accuracy"
        ]
        if score > best:
            best, stale = score, 0
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }
        else:
            stale += 1
            if stale >= 8:
                break
    model.load_state_dict(best_state)
    return {
        "train_frames": len(train_indices),
        "test_frames": len(test_indices),
        "test": raw_attack_metrics(model, test, device),
    }


def run_posthoc_attack(
    model: WiFiLocNet,
    attack_train,
    attack_test,
    seed: int,
    device: torch.device,
    max_per_grid: int = 500,
    attack_epochs: int = 50,
) -> dict:
    train_indices = balanced_grid_indices(attack_train, max_per_grid, seed)
    test_indices = balanced_grid_indices(attack_test, 0, seed + 1)
    train = subset(attack_train, train_indices)
    test = subset(attack_test, test_indices)
    result = {
        "train_frames": len(train_indices),
        "test_frames": len(test_indices),
        "layers": {},
    }
    for layer in ("hidden", "conv"):
        features, locations, labels = collect_features(model, train, layer, device)
        test_features, test_locations, test_labels = collect_features(
            model, test, layer, device
        )
        layer_results = {}
        for style in ("linear", "mlp", "deep"):
            layer_results[style] = train_feature_attacker(
                features,
                labels,
                locations,
                test_features,
                test_labels,
                test_locations,
                style,
                False,
                seed,
                device,
                attack_epochs,
            )
        layer_results["conditional_deep"] = train_feature_attacker(
            features,
            labels,
            locations,
            test_features,
            test_labels,
            test_locations,
            "deep",
            True,
            seed,
            device,
            attack_epochs,
        )
        result["layers"][layer] = layer_results
    return result


def penalties(z, grids, devices, device_logits):
    """Return the four privacy terms individually for diagnostics."""
    return (
        uniform_loss(device_logits),
        global_moment_loss(z, devices),
        moment_loss(z, grids, devices),
        compactness_loss(z, grids),
    )


if __name__ == "__main__":
    torch.set_num_threads(2)
    set_seed(42)
    for carriers in (122, 250):
        frames = torch.randn(75, 2, carriers, 4)
        grids = torch.arange(25).repeat(3)
        devices = torch.arange(3).repeat_interleave(25)
        model, head = WiFiLocNet(), ConditionalDeviceHead()
        _, z = model.hidden(frames)
        values = penalties(z, grids, devices, head(z, grids))
        total = sum(weight * term for weight, term in zip((3, 0.10, 2, 0.20), values))
        total.backward()
        assert (
            torch.isfinite(total)
            and torch.isfinite(model.features[0].weight.grad).all()
        )
        print(f"PASS | {carriers} subcarriers | synthetic objective and gradients")
