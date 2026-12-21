"""Static guard against direct target fields entering modeling scripts."""

from __future__ import annotations

import ast
import json
from pathlib import Path
from typing import Dict, List


ROOT = Path(__file__).resolve().parent
MODEL_SCRIPTS = (
    "run_baselines.py",
    "run_cnn_oracles.py",
    "run_coarse_leakage.py",
    "run_release_policy_audit.py",
)
PROHIBITED_LITERALS = {
    "label_loc",
    "label_grid",
    "label_position",
    "position_name",
    "packet_idx",
}


def main() -> None:
    violations: List[Dict] = []
    checked: List[str] = []
    for name in MODEL_SCRIPTS:
        path = ROOT / name
        source = path.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(path))
        checked.append(str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                if node.value in PROHIBITED_LITERALS:
                    violations.append(
                        {"path": str(path), "line": node.lineno, "literal": node.value}
                    )

    data_source = (ROOT / "bfm_data.py").read_text(encoding="utf-8")
    tree = ast.parse(data_source, filename=str(ROOT / "bfm_data.py"))
    feature_reads = [
        node.lineno
        for node in ast.walk(tree)
        if isinstance(node, ast.Constant) and node.value == "features"
    ]
    result = {
        "status": "pass" if not violations and feature_reads else "fail",
        "checked_model_scripts": checked,
        "prohibited_literals": sorted(PROHIBITED_LITERALS),
        "violations": violations,
        "bfm_data_feature_literal_lines": feature_reads,
        "scope": (
            "Static allowlist guard. Ground-truth grid/device labels remain in groups for "
            "supervision and metrics, but prohibited record fields cannot be read by model scripts."
        ),
    }
    output = ROOT / "results" / "feature_isolation_check.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if result["status"] != "pass":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
