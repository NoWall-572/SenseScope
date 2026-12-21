"""Run capability contract tests and persist a machine-readable result."""

from __future__ import annotations

import io
import json
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"


def main() -> None:
    suite = unittest.defaultTestLoader.discover(str(ROOT), pattern="test_capability_policy.py")
    stream = io.StringIO()
    result = unittest.TextTestRunner(stream=stream, verbosity=2).run(suite)
    report = {
        "status": "pass" if result.wasSuccessful() else "fail",
        "tests_run": result.testsRun,
        "failures": len(result.failures),
        "errors": len(result.errors),
        "skipped": len(result.skipped),
        "test_output": stream.getvalue().splitlines(),
        "scope": "single-process capability service",
    }
    RESULTS.mkdir(exist_ok=True)
    output = RESULTS / "capability_policy_tests.json"
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if not result.wasSuccessful():
        raise SystemExit(1)


if __name__ == "__main__":
    main()
