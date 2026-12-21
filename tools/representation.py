"""Summarize recorded runs, evaluate archived locators, refit probes or train from BFM."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from statistics import mean, stdev

from fetch_data import DATA, ROOT, fetch

REFERENCE = ROOT / "reference" / "representation"
sys.path.insert(0, str(ROOT / "localization"))
PAPER_SEEDS = tuple(range(42, 47))
PIPELINES = {
    "global": "global_only",
    "global_adv": "global_adversarial",
    "finetuned": "fine_tuned",
    "finetuned_adv": "fine_tuned_adversarial",
}
COLUMNS = (
    "band_mhz",
    "pipeline",
    "grid_mean",
    "grid_sd",
    "hidden_ba_mean",
    "hidden_ba_sd",
    "conv_ba_mean",
    "conv_ba_sd",
)


def measure(result: dict):
    """Select the strongest probe separately for each layer of one frozen checkpoint."""

    def strongest(layer):
        scores = result["attack"]["layers"][layer]
        if set(scores) != {"linear", "mlp", "deep", "conditional_deep"}:
            raise ValueError(f"Incomplete probe suite for {layer}")
        return max(row["balanced_accuracy"] for row in scores.values())

    return result["location"]["macro_accuracy"], strongest("hidden"), strongest("conv")


def summarize(band, runs):
    rows = []
    for pipeline, name in PIPELINES.items():
        triples = []
        for record in runs:
            if name.startswith("global"):
                triples.append(measure(record[name]))
            else:
                targets = record["targets"]
                if (
                    set(targets)
                    != {40: {"75", "2A", "C4"}, 80: {"75", "08", "1C"}}[band]
                ):
                    raise ValueError(f"Missing or unexpected target in {band} MHz")
                triples.append(
                    tuple(
                        mean(col)
                        for col in zip(*(measure(v[name]) for v in targets.values()))
                    )
                )
        row = [str(band), pipeline]
        for values in zip(*triples):
            row.extend(
                [
                    f"{100 * mean(values):.2f}",
                    f"{100 * stdev(values):.2f}" if len(values) > 1 else "",
                ]
            )
        rows.append(row)
    return rows


def write_summary(out, rows):
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(COLUMNS)
        writer.writerows(rows)
    for row in rows:
        print(
            f"{row[0]} MHz | {row[1]:14} | grid {row[2]}% | hidden {row[4]}% | conv {row[6]}%"
        )
    print(f"Saved {out}")


def archived(band, seed):
    return json.loads(
        (REFERENCE / f"{band}MHz" / f"seed_{seed}.json").read_text(encoding="utf-8")
    )


def evaluate(args, band, entries, device, out):
    import privacy_objective as protocol
    from representation_data import load_pools
    from safetensors.torch import load_file

    probing = args.command == "probe"
    parts = ["final_test", "attacker_auxiliary"] if probing else ["final_test"]
    pools = load_pools(args.root, band, entries, parts)
    test = pools["final_test"]
    results = []
    for row in entries:
        if "seed" not in row:
            continue
        seed, model_name = row["seed"], row["model"]
        net = protocol.WiFiLocNet().to(device)
        net.load_state_dict(load_file(str(args.root / row["path"])), strict=True)
        net.eval()
        measured = protocol.location_metrics(net, test, device)
        record = archived(band, seed)[model_name]
        reference = record["location"]["macro_accuracy"]
        summary = {
            "seed": seed,
            "model": model_name,
            "location": measured,
            "recorded_macro_accuracy": reference,
            "sha256": row["sha256"],
        }
        print(
            f"{band} MHz | {seed} | {model_name} | grid {measured['macro_accuracy']:.4%} | recorded {reference:.4%}",
            flush=True,
        )
        if probing:
            protocol.set_seed(seed)
            summary["attack"] = protocol.run_posthoc_attack(
                net, pools["attacker_auxiliary"], test, seed, device
            )
            _, hidden, conv = measure(summary)
            print(f"Fresh probes | hidden {hidden:.2%} | conv {conv:.2%}", flush=True)
        results.append(summary)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{band}MHz.json").write_text(
        json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def train(args, band, entries, device, out):
    import privacy_objective as protocol
    from representation_data import load_pools

    smoke = args.command == "smoke"
    settings = protocol.run_settings(smoke)
    pools = load_pools(args.root, band, entries, limit=settings["max_frames"])
    runs = []
    for seed in args.seeds:
        directory = out / f"{band}MHz" / f"seed_{seed}"
        runs.append(
            protocol.train_seed(f"{band}MHz", seed, pools, device, directory, smoke)
        )
    return summarize(band, runs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command", choices=["summary", "evaluate", "probe", "smoke", "train"]
    )
    parser.add_argument("--band", choices=["40", "80", "both"], default="both")
    parser.add_argument("--seeds", type=int, nargs="+", choices=PAPER_SEEDS)
    parser.add_argument(
        "--model",
        choices=("global_only", "global_adversarial"),
        help="Select a single archived condition for evaluate or probe",
    )
    parser.add_argument("--root", type=Path, default=DATA)
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "runs" / "representation"
    )
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()
    bands = [40, 80] if args.band == "both" else [int(args.band)]
    args.seeds = args.seeds or ([42] if args.command == "smoke" else list(PAPER_SEEDS))
    if len(args.seeds) != len(set(args.seeds)):
        parser.error("Specify each seed once")
    if args.model and args.command not in ("probe", "evaluate"):
        parser.error("--model applies only to evaluate and probe")
    if args.model == "global_adversarial" and 80 in bands:
        parser.error(
            "Archived global_adversarial weights are available at 40 MHz. Use --band 40 or train at 80 MHz."
        )
    out = args.output_dir / args.command
    if args.command == "summary":
        rows = [
            row
            for b in bands
            for row in summarize(b, [archived(b, s) for s in args.seeds])
        ]
        if sorted(args.seeds) == list(PAPER_SEEDS):
            with REFERENCE.with_suffix(".csv").open(encoding="utf-8-sig") as f:
                expected = [r for r in csv.reader(f) if r[0] in {str(b) for b in bands}]
            if rows != expected:
                raise ValueError(
                    "Archived runs differ from reference/representation.csv"
                )
            print("Verified all selected rows against the paper table")
        write_summary(out / "summary.csv", rows)
        return

    import torch

    torch.set_num_threads(min(6, torch.get_num_threads()))
    device = torch.device(
        "cpu" if args.cpu or not torch.cuda.is_available() else "cuda"
    )
    training = args.command in ("train", "smoke")
    if training:
        for b in bands:
            for seed in args.seeds:
                target = out / f"{b}MHz" / f"seed_{seed}"
                if target.exists():
                    parser.error(
                        f"Output exists: {target}. Choose another --output-dir."
                    )
    rows = []
    for b in bands:
        entries = fetch(
            str(b),
            "training" if training else "representation",
            args.root,
            offline=args.offline,
            seeds=args.seeds,
            model=args.model,
        )
        if training:
            rows.extend(train(args, b, entries, device, out))
        else:
            evaluate(args, b, entries, device, out)
    if rows:
        write_summary(out / "summary.csv", rows)


if __name__ == "__main__":
    main()
