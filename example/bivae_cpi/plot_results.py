# -*- coding: utf-8 -*-
# Copyright (C) 2022-2026 Beijing QBoson Quantum Technology Co., Ltd.
#
# SPDX-License-Identifier: Apache-2.0
"""Render comparison figures from saved BiVAE-CPI benchmark JSON summaries."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
from matplotlib import pyplot as plt  # pylint: disable=wrong-import-position


MODEL_LABELS = {
    "bivae": "BiVAE\n(Gaussian)",
    "bernvae": "BiBernVAE\n(Uncoupled)",
    "qbmvae": "BiQBMVAE\n(KPP BM)",
}
MODEL_COLORS = {
    "bivae": "#5B8FF9",
    "bernvae": "#9EA7B4",
    "qbmvae": "#E8684A",
}


def plot_summaries(summary_paths: list[Path], output_path: Path) -> None:
    """Plot multi-seed ROC-AUC, AUPRC, and F1 bars for one or more datasets."""
    summaries = [json.loads(p.read_text(encoding="utf-8")) for p in summary_paths]
    num_ds = len(summaries)
    fig, axes = plt.subplots(1, num_ds, figsize=(6.2 * num_ds, 4.4), squeeze=False)
    metrics = [("auc", "ROC-AUC"), ("auprc", "AUPRC"), ("f1", "F1")]
    model_order = ["bivae", "bernvae", "qbmvae"]

    for col, summary in enumerate(summaries):
        ax = axes[0, col]
        present = [m for m in model_order if m in summary["models"]]
        x_base = np.arange(len(metrics))
        width = 0.24
        offsets = np.linspace(
            -width * (len(present) - 1) / 2.0,
            width * (len(present) - 1) / 2.0,
            len(present),
        )

        all_vals = []
        for offset, model_key in zip(offsets, present):
            stats = summary["models"][model_key]["summary"]
            means = [stats[m][ "mean"] for m, _ in metrics]
            stds = [stats[m]["std"] for m, _ in metrics]
            all_vals.extend(means)
            bars = ax.bar(
                x_base + offset,
                means,
                width=width,
                yerr=stds,
                capsize=3,
                label=MODEL_LABELS[model_key].replace("\n", " "),
                color=MODEL_COLORS[model_key],
                edgecolor="#222222",
                linewidth=0.6,
            )
            for bar, mean_val, std_val in zip(bars, means, stds):
                ax.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    mean_val + std_val + 0.003,
                    f"{mean_val:.3f}",
                    ha="center",
                    va="bottom",
                    fontsize=8,
                )

        ymin = max(0.0, min(all_vals) - 0.08)
        ax.set_ylim(ymin, min(1.02, max(all_vals) + 0.04))
        ax.set_xticks(x_base)
        ax.set_xticklabels([label for _, label in metrics])
        ds_title = (
            "C. elegans"
            if summary["dataset"] == "celegans"
            else summary["dataset"].title()
        )
        ax.set_title(
            f"{ds_title} ({summary['split_mode']}, {len(summary['seeds'])} seeds)"
        )
        ax.set_ylabel("Score")
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        if col == 0:
            ax.legend(frameon=True, fontsize=8.5, loc="lower right")

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def main(argv: list[str] | None = None) -> None:
    """CLI entry point."""
    parser = argparse.ArgumentParser(
        description="Plot BiVAE vs BiQBMVAE comparison charts from summary JSONs."
    )
    parser.add_argument(
        "--summaries",
        type=Path,
        nargs="+",
        required=True,
        help="One or more summary_*.json files written by train_benchmark.py.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parent / "reference_results" / "comparison.png",
    )
    args = parser.parse_args(argv)
    plot_summaries(args.summaries, args.output)
    print(f"Wrote figure to {args.output}")


if __name__ == "__main__":
    main()
