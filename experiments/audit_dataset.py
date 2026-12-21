"""Profile all existing BFM captures without modifying raw data."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
import os
from pathlib import Path
from typing import Dict, List

import numpy as np

from bfm_data import (
    DEVICE_ORDER,
    EXPECTED_MAC_BY_BANDWIDTH,
    discover_files,
    load_records,
    record_date,
    record_subposition,
)


def jsonable(value):
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Cannot serialize {type(value)!r}")


def audit(material_root: Path, output_dir: Path, hash_limit: int) -> Dict:
    items = discover_files(material_root)
    if not items:
        raise RuntimeError(f"No BFM files found below {material_root}")

    output_dir.mkdir(parents=True, exist_ok=True)
    manifest: List[Dict] = []
    anomalies: List[Dict] = []
    sampled_hash_owners = defaultdict(list)

    for file_idx, item in enumerate(items, start=1):
        records = load_records(item.path)
        if not records:
            anomalies.append({"severity": "critical", "path": str(item.path), "issue": "empty_file"})
            continue

        first_keys = tuple(sorted(records[0].keys()))
        shapes = Counter()
        dtypes = Counter()
        embedded_devices = Counter()
        embedded_locations = Counter()
        subpositions = Counter()
        dates = Counter()
        nonfinite_values = 0

        for record_idx, record in enumerate(records):
            frame = np.asarray(record.get("features"))
            shapes[str(tuple(frame.shape))] += 1
            dtypes[str(frame.dtype)] += 1
            nonfinite_values += int(frame.size - np.count_nonzero(np.isfinite(frame)))
            embedded_devices[str(record.get("label_dev"))] += 1
            embedded_locations[str(record.get("label_loc"))] += 1
            subpositions[str(record_subposition(record))] += 1
            dates[record_date(record, item.date)] += 1

            if record_idx < hash_limit:
                digest = hashlib.blake2b(frame.tobytes(), digest_size=12).hexdigest()
                sampled_hash_owners[digest].append((str(item.path), record_idx))

        expected_raw = EXPECTED_MAC_BY_BANDWIDTH[item.bandwidth_mhz][item.canonical_device]
        if expected_raw != item.raw_mac:
            anomalies.append(
                {
                    "severity": "high",
                    "path": str(item.path),
                    "issue": "unexpected_mac_for_bandwidth",
                    "detail": f"expected {expected_raw}, got {item.raw_mac}",
                }
            )
        if item.path.parent.name.upper() != item.raw_mac:
            anomalies.append(
                {
                    "severity": "high",
                    "path": str(item.path),
                    "issue": "folder_filename_mac_mismatch",
                }
            )
        expected_location = str(item.grid - 1)
        if item.kind == "loc" and set(embedded_locations) != {expected_location}:
            anomalies.append(
                {
                    "severity": "high",
                    "path": str(item.path),
                    "issue": "embedded_location_mismatch",
                    "detail": f"expected {expected_location}, got {sorted(embedded_locations)}",
                }
            )
        expected_device_label = str(DEVICE_ORDER.index(item.canonical_device))
        if set(embedded_devices) != {expected_device_label}:
            anomalies.append(
                {
                    "severity": "high",
                    "path": str(item.path),
                    "issue": "embedded_device_label_not_canonical",
                    "detail": f"expected {expected_device_label}, got {sorted(embedded_devices)}; use path-based canonical mapping",
                }
            )
        if nonfinite_values:
            anomalies.append(
                {
                    "severity": "critical",
                    "path": str(item.path),
                    "issue": "nonfinite_feature_values",
                    "detail": str(nonfinite_values),
                }
            )
        if len(shapes) != 1 or len(dtypes) != 1:
            anomalies.append(
                {
                    "severity": "high",
                    "path": str(item.path),
                    "issue": "mixed_shape_or_dtype_within_file",
                }
            )

        manifest.append(
            {
                "path": str(item.path.relative_to(material_root)),
                "bandwidth_mhz": item.bandwidth_mhz,
                "date_from_filename": item.date,
                "raw_mac": item.raw_mac,
                "canonical_device": item.canonical_device,
                "kind": item.kind,
                "grid": item.grid,
                "file_bytes": item.path.stat().st_size,
                "records": len(records),
                "keys": "|".join(first_keys),
                "shapes": json.dumps(shapes, sort_keys=True),
                "dtypes": json.dumps(dtypes, sort_keys=True),
                "embedded_device_labels": json.dumps(embedded_devices, sort_keys=True),
                "embedded_location_labels": json.dumps(embedded_locations, sort_keys=True),
                "subpositions": json.dumps(subpositions, sort_keys=True),
                "metadata_dates": json.dumps(dates, sort_keys=True),
                "nonfinite_values": nonfinite_values,
            }
        )
        if file_idx % 10 == 0 or file_idx == len(items):
            print(f"audited {file_idx}/{len(items)} files")

    duplicate_groups = [owners for owners in sampled_hash_owners.values() if len(owners) > 1]
    cross_file_duplicate_groups = [
        owners for owners in duplicate_groups if len({owner[0] for owner in owners}) > 1
    ]
    for owners in cross_file_duplicate_groups[:100]:
        anomalies.append(
            {
                "severity": "high",
                "path": owners[0][0],
                "issue": "sampled_exact_frame_duplicate_across_files",
                "detail": json.dumps(owners, ensure_ascii=False),
            }
        )

    manifest_path = output_dir / "dataset_manifest.csv"
    with manifest_path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(manifest[0].keys()))
        writer.writeheader()
        writer.writerows(manifest)

    anomaly_path = output_dir / "dataset_anomalies.csv"
    anomaly_fields = ["severity", "path", "issue", "detail"]
    with anomaly_path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=anomaly_fields)
        writer.writeheader()
        for row in anomalies:
            writer.writerow({key: row.get(key, "") for key in anomaly_fields})

    by_domain = defaultdict(lambda: {"files": 0, "records": 0, "bytes": 0, "grids": set(), "dates": set()})
    for row in manifest:
        key = f"{row['bandwidth_mhz']}MHz/{row['canonical_device']}/{row['kind']}"
        by_domain[key]["files"] += 1
        by_domain[key]["records"] += row["records"]
        by_domain[key]["bytes"] += row["file_bytes"]
        by_domain[key]["grids"].add(row["grid"])
        by_domain[key]["dates"].add(row["date_from_filename"])

    summary = {
        "source_root": os.path.relpath(material_root, Path.cwd()).replace("\\", "/"),
        "files": len(manifest),
        "records": sum(row["records"] for row in manifest),
        "bytes": sum(row["file_bytes"] for row in manifest),
        "domains": {
            key: {
                **{k: v for k, v in values.items() if k not in {"grids", "dates"}},
                "grids": sorted(values["grids"]),
                "dates": sorted(values["dates"]),
            }
            for key, values in sorted(by_domain.items())
        },
        "schema_profiles": [
            {
                "bandwidth_mhz": bandwidth,
                "keys": keys.split("|"),
                "shapes": list(shapes),
                "dtypes": list(dtypes),
            }
            for bandwidth, keys, shapes, dtypes in sorted(
                {
                    (
                        row["bandwidth_mhz"],
                        row["keys"],
                        tuple(sorted(json.loads(row["shapes"]).keys())),
                        tuple(sorted(json.loads(row["dtypes"]).keys())),
                    )
                    for row in manifest
                }
            )
        ],
        "sampled_hashes_per_file": hash_limit,
        "sampled_duplicate_groups": len(duplicate_groups),
        "sampled_cross_file_duplicate_groups": len(cross_file_duplicate_groups),
        "anomaly_counts": dict(Counter(row["issue"] for row in anomalies)),
        "known_design_risks": [
            "Raw MAC suffix changes with bandwidth for iPad and phone; use canonical_device.",
            "40 MHz embedded label_dev values were created independently and are not canonical across folders.",
            "40 and 80 MHz schemas and subcarrier counts differ; cross-bandwidth claims require an explicit transform.",
            "Each device/date combination is a collection domain, so device, date, and session effects are partly confounded.",
            "Grid coordinates are assumed row-major until the physical placement map is independently confirmed.",
        ],
        "outputs": {"manifest": str(manifest_path), "anomalies": str(anomaly_path)},
    }
    summary_path = output_dir / "dataset_audit_summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2, default=jsonable), encoding="utf-8")
    print(f"wrote {summary_path}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--material-root", type=Path, default=Path(__file__).resolve().parents[1] / "data")
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent / "results")
    parser.add_argument("--hash-limit", type=int, default=128)
    args = parser.parse_args()
    audit(args.material_root, args.output_dir, args.hash_limit)


if __name__ == "__main__":
    main()
