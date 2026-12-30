#!/usr/bin/env python3
"""Plot the descriptive performance overview used in RQ1.

The original plotting script is preserved at
an earlier ad-hoc plotting script. Its error bars encoded numerical
gaps to published values as if they were symmetric uncertainty intervals. This
version therefore plots reproduced scores only; formal published-anchor
comparisons are reported by ``plot_reproduction_forest.py``.

The nine non-LineVul rows retain the reproduction records from the original
script. LineVul is loaded from the five current Big-Vul RQ1 test artifacts and
uses test accuracy plus vulnerable-class precision, recall, and F1.

Run from the repository root:
    python scripts/plot_reprod_bar.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parent.parent
RUN_DIR = ROOT / "output" / "rq1_f1pos_bigvul"
OUT_DIR = ROOT / "output" / "figs"
EXPECTED_SEEDS = {42, 1234, 2025, 3407, 777}

METHODS = [
    "VulDeePecker",
    "ReGVD",
    "LineVul",
    "DeepWukong",
    "Devign",
    "VDET",
    "CodeBERT",
    "VulBERTa",
    "DCKM",
    "TrVD",
]

# Reproduction records retained from the original figure script. LineVul is
# overwritten below from the current five-seed test artifacts.
SCORES = {
    "Accuracy": [87.33, 62.37, np.nan, 99.04, 56.13, 98.94, 62.30, 64.68, 99.30, 84.99],
    "Precision": [87.33, 61.50, np.nan, 98.47, 50.12, 97.68, 59.81, 59.38, 64.40, 86.17],
    "Recall": [87.33, 61.19, np.nan, 97.98, 71.15, 93.08, 63.05, 59.22, 80.24, 84.99],
    "F1": [87.33, 61.24, np.nan, 94.03, 59.12, 95.23, 58.44, 59.30, 82.60, 85.21],
}


def load_linevul_test_means() -> dict[str, float]:
    paths = sorted(RUN_DIR.glob("bigvul_linevul_weighted__ppns1p0_seed*/metrics.json"))
    if len(paths) != len(EXPECTED_SEEDS):
        raise RuntimeError(f"expected 5 LineVul test artifacts, found {len(paths)}")

    fields = {
        "Accuracy": "test_acc",
        "Precision": "test_precision_pos",
        "Recall": "test_recall_pos",
        "F1": "test_f1_pos",
    }
    records = [json.loads(path.read_text()) for path in paths]
    seeds = {int(record["seed"]) for record in records}
    if seeds != EXPECTED_SEEDS:
        raise RuntimeError(f"unexpected LineVul seeds: {sorted(seeds)}")

    for record in records:
        missing = (set(fields.values()) | {"test_file"}) - record.keys()
        if missing:
            raise KeyError(f"seed {record['seed']} lacks test fields: {sorted(missing)}")

    return {
        metric: 100.0 * float(np.mean([record[field] for record in records]))
        for metric, field in fields.items()
    }


def main() -> int:
    linevul = load_linevul_test_means()
    linevul_index = METHODS.index("LineVul")
    for metric, value in linevul.items():
        SCORES[metric][linevul_index] = value

    order = np.argsort(-np.asarray(SCORES["Accuracy"], dtype=float))
    methods = [METHODS[index] for index in order]
    y_pos = np.arange(len(methods))

    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 9,
        "axes.linewidth": 0.6,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
    })
    fig, axes = plt.subplots(2, 2, figsize=(7.0, 4.8), sharex=True)
    base_color = "#a56bc0"
    highlight_color = "#5b4b9a"

    for ax, metric in zip(axes.flat, ("Accuracy", "Precision", "Recall", "F1")):
        values = np.asarray(SCORES[metric], dtype=float)[order]
        colors = [highlight_color if method == "LineVul" else base_color for method in methods]
        bars = ax.barh(y_pos, values, color=colors, alpha=0.88, height=0.68)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(methods)
        ax.invert_yaxis()
        ax.set_xlim(0, 100)
        ax.set_xlabel(f"{metric} (%)")
        ax.grid(axis="x", color="#d9d9d9", linewidth=0.45, alpha=0.7)
        ax.set_axisbelow(True)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)

        linevul_position = methods.index("LineVul")
        linevul_bar = bars[linevul_position]
        ax.text(
            min(linevul_bar.get_width() + 1.5, 96.0),
            linevul_bar.get_y() + linevul_bar.get_height() / 2,
            f"{linevul_bar.get_width():.1f}",
            va="center",
            ha="left",
            color=highlight_color,
            fontsize=8,
        )

    fig.tight_layout(h_pad=1.0, w_pad=1.2)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for suffix in ("pdf", "png"):
        fig.savefig(OUT_DIR / f"reprod_bar.{suffix}", dpi=300, bbox_inches="tight")
    plt.close(fig)

    print("LineVul Big-Vul test means:")
    for metric, value in linevul.items():
        print(f"  {metric:9s} {value:.4f}%")
    print(f"wrote {OUT_DIR / 'reprod_bar.pdf'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
