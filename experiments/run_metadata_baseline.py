"""Direct-label audit and sanitized metadata-only location baseline.

The unsafe audit documents fields that trivially encode the target.  The
actual negative-control classifier uses only file-level operational metadata:
capture length, date and canonical device.  It never consumes a path/filename,
grid, label field, subposition, position name or packet-level BFM value.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Callable, Dict, List, Sequence, Tuple

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.neighbors import NearestCentroid
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from bfm_data import BFMFile, DEVICE_ORDER, discover_files, load_records
from run_cnn_oracles import balanced_present


PROHIBITED_MODEL_FIELDS = (
    "label_loc",
    "label_grid",
    "label_position",
    "metadata.grid",
    "filename_grid",
    "path",
)


def direct_label_audit(items: Sequence[BFMFile]) -> Dict:
    counts = {
        "loc_records": 0,
        "label_loc_exact": 0,
        "label_grid_exact": 0,
        "metadata_grid_exact": 0,
        "test_records": 0,
        "test_40_metadata_suffix_equals_grid": 0,
    }
    for item in items:
        records = load_records(item.path)
        if item.kind == "loc":
            counts["loc_records"] += len(records)
            for record in records:
                counts["label_loc_exact"] += int(record.get("label_loc") == item.grid - 1)
                counts["label_grid_exact"] += int(record.get("label_grid") == item.grid)
                metadata = record.get("metadata")
                counts["metadata_grid_exact"] += int(
                    isinstance(metadata, dict) and str(metadata.get("grid")) == str(item.grid)
                )
        else:
            counts["test_records"] += len(records)
            if item.bandwidth_mhz == 40:
                counts["test_40_metadata_suffix_equals_grid"] += sum(
                    int(
                        isinstance(record.get("metadata"), str)
                        and record["metadata"].rsplit("_", 1)[-1] == str(item.grid)
                    )
                    for record in records
                )
    loc_n = max(1, counts["loc_records"])
    test_n = max(1, counts["test_records"])
    return {
        **counts,
        "rates": {
            "label_loc_exact_over_loc_records": counts["label_loc_exact"] / loc_n,
            "label_grid_exact_over_loc_records": counts["label_grid_exact"] / loc_n,
            "metadata_grid_exact_over_loc_records": counts["metadata_grid_exact"] / loc_n,
            "test_40_metadata_suffix_equals_grid_over_all_test_records": (
                counts["test_40_metadata_suffix_equals_grid"] / test_n
            ),
        },
        "severity": "critical for any model that ingests record dictionaries or filenames without an allowlist",
        "required_allowlist": ["features"],
        "prohibited_model_fields": list(PROHIBITED_MODEL_FIELDS),
    }


def date_number(value: str) -> float:
    if len(value) == 4 and value.isdigit():
        return float(int(value[:2]) * 31 + int(value[2:]))
    return 0.0


def file_features(item: BFMFile, records: int) -> np.ndarray:
    device = np.asarray([item.canonical_device == name for name in DEVICE_ORDER], dtype=np.float32)
    return np.concatenate(
        [
            np.asarray([np.log1p(records), date_number(item.date)], dtype=np.float32),
            device,
        ]
    )


def build_file_dataset(items: Sequence[BFMFile]) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    x: List[np.ndarray] = []
    y: List[int] = []
    devices: List[str] = []
    for item in items:
        records = len(load_records(item.path))
        x.append(file_features(item, records))
        y.append(item.grid - 1)
        devices.append(item.canonical_device)
    return np.stack(x), np.asarray(y, dtype=np.int64), devices


def factories(seed: int) -> Dict[str, Callable[[], object]]:
    return {
        "nearest_centroid": lambda: make_pipeline(StandardScaler(), NearestCentroid()),
        "logistic": lambda: make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=1000, class_weight="balanced", random_state=seed),
        ),
        "random_forest": lambda: RandomForestClassifier(
            n_estimators=500,
            min_samples_leaf=1,
            class_weight="balanced_subsample",
            random_state=seed,
            n_jobs=-1,
        ),
    }


def select_model_leave_device_out(
    x: np.ndarray, y: np.ndarray, devices: Sequence[str], seed: int
) -> Tuple[str, Dict[str, float]]:
    scores: Dict[str, List[float]] = {name: [] for name in factories(seed)}
    devices_array = np.asarray(devices)
    for held_out in DEVICE_ORDER:
        train = devices_array != held_out
        val = devices_array == held_out
        for name, factory in factories(seed).items():
            model = factory()
            model.fit(x[train], y[train])
            scores[name].append(balanced_present(y[val], model.predict(x[val])))
    means = {name: float(np.mean(values)) for name, values in scores.items()}
    return max(means, key=means.get), means


def run_bandwidth(items: Sequence[BFMFile], bandwidth: int, seed: int) -> Dict:
    loc = [item for item in items if item.bandwidth_mhz == bandwidth and item.kind == "loc"]
    test = [item for item in items if item.bandwidth_mhz == bandwidth and item.kind == "test"]
    x_train, y_train, train_devices = build_file_dataset(loc)
    x_test, y_test, test_devices = build_file_dataset(test)
    selected, validation = select_model_leave_device_out(x_train, y_train, train_devices, seed)
    model = factories(seed)[selected]()
    model.fit(x_train, y_train)
    pred = model.predict(x_test)
    present = np.unique(y_test)
    return {
        "grain": "one sample per capture file",
        "features": ["log1p(file_frame_count)", "date_number", "canonical_device_onehot"],
        "explicitly_excluded": list(PROHIBITED_MODEL_FIELDS) + [
            "subposition",
            "position_name",
            "packet_idx",
            "BFM features",
        ],
        "model_selection": "mean balanced accuracy across three leave-one-device-out folds",
        "validation_balanced_accuracy_by_model": validation,
        "selected_model": selected,
        "train_files": len(y_train),
        "test_files": len(y_test),
        "tested_grids": sorted((np.unique(y_test) + 1).tolist()),
        "test_accuracy": float(accuracy_score(y_test, pred)),
        "test_balanced_accuracy_present_classes": balanced_present(y_test, pred),
        "test_macro_f1_present_classes": float(
            f1_score(y_test, pred, labels=present, average="macro", zero_division=0)
        ),
        "test_predictions": [
            {
                "device": device,
                "true_grid": int(truth) + 1,
                "predicted_grid": int(guess) + 1,
            }
            for device, truth, guess in zip(test_devices, y_test, pred)
        ],
        "interpretation": "Any above-chance result is operational-metadata leakage, not BFM sensing ability.",
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--material-root", type=Path, default=Path(__file__).resolve().parents[1] / "data")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parent / "results" / "metadata_baseline.json",
    )
    parser.add_argument("--seed", type=int, default=20260802)
    args = parser.parse_args()
    items = discover_files(args.material_root, [40, 80])
    output = {
        "seed": args.seed,
        "direct_label_audit": direct_label_audit(items),
        "sanitized_metadata_baseline": {
            f"{bandwidth}MHz": run_bandwidth(items, bandwidth, args.seed)
            for bandwidth in (40, 80)
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
