"""Create a publication-oriented static figure for the release-policy audit."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


STYLE = {
    "hard": ("Hard", "#30343B", "o", "-"),
    "prob_fp32": ("Probability FP32", "#174A7E", "s", "-"),
    "prob_temp2": ("Temperature 2", "#2E6EA6", "^", "--"),
    "prob_q2bit": ("Probability 2-bit", "#68A0CF", "D", "-."),
    "prob_q4bit": ("Probability 4-bit", "#9BC4E2", "v", ":"),
    "dwell3": ("Dwell 3", "#C65D09", "P", "--"),
    "dwell5": ("Dwell 5", "#F0A35E", "X", "-."),
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input",
        type=Path,
        default=Path(__file__).resolve().parent / "results" / "release_policy_multiseed_summary.json",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "results" / "figures",
    )
    args = parser.parse_args()
    data = json.loads(args.input.read_text(encoding="utf-8"))
    qs = [int(value) for value in data["query_budgets"]]

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.titlesize": 10,
            "axes.labelsize": 9,
            "legend.fontsize": 7.5,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "axes.edgecolor": "#40444B",
            "axes.labelcolor": "#25282D",
            "xtick.color": "#40444B",
            "ytick.color": "#40444B",
        }
    )
    figure, axes = plt.subplots(1, 2, figsize=(11.5, 5.8), constrained_layout=False)
    figure.subplots_adjust(left=0.07, right=0.965, top=0.76, bottom=0.29, wspace=0.31)
    figure.suptitle(
        "Fixed release-policy audit on existing 80 MHz captures",
        y=0.96,
        x=0.07,
        ha="left",
        fontsize=13,
        fontweight="semibold",
        color="#202329",
    )
    figure.text(
        0.07,
        0.875,
        "Mean across five optimization seeds; error bars/bands show seed SD, not independent-session uncertainty.",
        ha="left",
        fontsize=8.5,
        color="#5A6068",
    )

    ax = axes[0]
    for name, policy in data["release_policies"].items():
        label, color, marker, line_style = STYLE[name]
        means = [policy["attacks"][str(q)]["balanced_accuracy"]["mean"] for q in qs]
        stds = [policy["attacks"][str(q)]["balanced_accuracy"]["sample_std"] for q in qs]
        ax.errorbar(
            qs,
            means,
            yerr=stds,
            color=color,
            marker=marker,
            linestyle=line_style,
            linewidth=1.45,
            markersize=4.5,
            capsize=2,
            label=label,
        )
    ax.axhline(0.04, color="#777D85", linewidth=1, linestyle=(0, (2, 2)))
    ax.text(1.05, 0.0415, "25-class chance = .04", color="#666C74", fontsize=7.5)
    ax.set_xscale("log")
    ax.set_xticks(qs, [str(q) for q in qs])
    ax.set_xlabel("Query budget q (ordered, non-overlapping frame blocks)")
    ax.set_ylabel("Fine-grid attack balanced accuracy")
    ax.set_title("A. Attack performance across query budgets", loc="left", fontweight="semibold")
    ax.set_ylim(0, max(0.14, ax.get_ylim()[1]))
    ax.grid(axis="y", color="#E1E4E8", linewidth=0.7)
    ax.spines[["top", "right"]].set_visible(False)

    ax = axes[1]
    q_focus = 20
    label_offsets = {
        "hard": (-7, -7),
        "prob_fp32": (-7, 6),
        "prob_temp2": (-7, -15),
        "prob_q2bit": (-7, 8),
        "prob_q4bit": (-7, 4),
        "dwell3": (4, -10),
        "dwell5": (4, 5),
    }
    for name, policy in data["release_policies"].items():
        label, color, marker, _ = STYLE[name]
        utility = policy["utility"]["end_to_end_balanced_accuracy_abstain_wrong"]
        attack = policy["attacks"][str(q_focus)]["balanced_accuracy"]
        ax.errorbar(
            utility["mean"],
            attack["mean"],
            xerr=utility["sample_std"],
            yerr=attack["sample_std"],
            color=color,
            marker=marker,
            markersize=6,
            linestyle="none",
            capsize=2,
        )
        offset = label_offsets[name]
        ax.annotate(
            label,
            (utility["mean"], attack["mean"]),
            xytext=offset,
            textcoords="offset points",
            fontsize=7.2,
            color="#30343B",
            ha="right" if name.startswith("prob_") or name == "hard" else "left",
        )
    ax.axvline(0.5, color="#777D85", linewidth=1, linestyle=(0, (2, 2)))
    ax.axhline(0.04, color="#777D85", linewidth=1, linestyle=(0, (2, 2)))
    ax.set_xlim(0.49, 0.74)
    ax.set_ylim(0, max(0.14, ax.get_ylim()[1]))
    ax.set_xlabel("Authorized coarse BA, abstention counted wrong")
    ax.set_ylabel(f"Fine-grid attack BA at q={q_focus}")
    ax.set_title("B. Authorized utility versus empirical leakage", loc="left", fontweight="semibold")
    ax.grid(color="#E1E4E8", linewidth=0.7)
    ax.spines[["top", "right"]].set_visible(False)

    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.52, 0.115),
        ncol=4,
        frameon=False,
        columnspacing=1.6,
        handlelength=2.2,
    )
    figure.text(
        0.07,
        0.025,
        "Source: release_policy_multiseed_summary.json. Dwell releases expose an explicit abstain symbol; no profile×q passed the robust improvement/regression gate.",
        fontsize=7.2,
        color="#666C74",
        ha="left",
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    png = args.output_dir / "release_policy_pareto.png"
    pdf = args.output_dir / "release_policy_pareto.pdf"
    figure.savefig(png, dpi=300, facecolor="white")
    figure.savefig(pdf, facecolor="white")
    plt.close(figure)
    print(f"wrote {png}")
    print(f"wrote {pdf}")


if __name__ == "__main__":
    main()
