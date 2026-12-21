"""Run the five published seeds, then build a table and (for policies) figures."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

from fetch_data import DATA, ROOT, fetch

SCRIPTS = ROOT / "experiments"
SEEDS = range(20260802, 20260807)


def run(script, *args):
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="8", MKL_NUM_THREADS="8")
    subprocess.run([sys.executable, str(SCRIPTS / script), *map(str, args)], check=True, env=env)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", choices=["cnn", "policies"])
    parser.add_argument("--root", default=DATA, type=Path)
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    cnn = args.study == "cnn"
    fetch("both" if cnn else "80", "captures", args.root, offline=args.offline)
    out = ROOT / "runs" / args.study
    out.mkdir(parents=True, exist_ok=True)
    paths = []
    for seed in SEEDS:
        path = out / f"seed_{seed}.json"
        paths.append(path)
        print(f"\n{args.study} | seed {seed}", flush=True)
        run("run_cnn_oracles.py" if cnn else "run_release_policy_audit.py",
            "--seed", seed, "--material-root", args.root, "--output", path)
    summary = out / "summary.json"
    extra = ["--tasks", "identity40,identity80,location40,location80"] if cnn else []
    run("aggregate_cnn_repeats.py" if cnn else "aggregate_release_policies.py",
        *paths, *extra, "--output", summary, "--csv-output", out / "summary.csv")
    if not cnn:
        run("plot_release_policy_audit.py", "--input", summary, "--output-dir", out / "figures")


if __name__ == "__main__":
    main()
