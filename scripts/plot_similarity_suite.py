#!/usr/bin/env python3
"""Paper figure: dataset separability (fig:similarity replacement).

Two panels from output/similarity_suite/summary.json:
  left  — D-values: mean pairwise cosine distance, within-class (intra) vs
          cross-class (inter);
  right — En-values: mean per-dimension Jensen–Shannon divergence, split-half
          within-class vs cross-class.
Separability shows as inter > intra. All datasets' vulnerable-vs-benign MMD
permutation tests are significant (p < 0.001) unless annotated.

Run:    conda run -n vuln python scripts/plot_similarity_suite.py
Output: output/figs/similarity_suite.{pdf,png}
"""
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
ORDER = ["CWE119", "CWE399", "Draper", "DiverseVul", "Big-Vul",
         "D2A", "ReVeal", "CodeXGLUE"]

mpl.rcParams.update({
    "font.family": "serif", "font.size": 7, "axes.titlesize": 7,
    "axes.labelsize": 7, "xtick.labelsize": 6.2, "ytick.labelsize": 6.5,
    "legend.fontsize": 6.2, "axes.linewidth": 0.6, "grid.linewidth": 0.35,
    "pdf.fonttype": 42, "ps.fonttype": 42,
})

INTRA = "#0072B2"   # Okabe–Ito blue
INTER = "#D55E00"   # Okabe–Ito vermillion


def main() -> int:
    d = json.loads((ROOT / "output/similarity_suite/summary.json").read_text())["datasets"]
    names = [n for n in ORDER if n in d and "error" not in d[n]]
    x = np.arange(len(names))
    w = 0.38

    fig, axes = plt.subplots(1, 2, figsize=(3.45, 1.95), dpi=200)
    panels = [("D-values (cosine distance)", "D_intra", "D_inter"),
              ("En-values (Jensen--Shannon)", "En_intra", "En_inter")]
    for ax, (title, ki, ke) in zip(axes, panels):
        vi = [d[n][ki] for n in names]
        ve = [d[n][ke] for n in names]
        ax.grid(axis="y", color="0.88", zorder=0)
        ax.set_axisbelow(True)
        ax.bar(x - w / 2, vi, w, color=INTRA, zorder=3, label="intra-class")
        ax.bar(x + w / 2, ve, w, color=INTER, zorder=3, label="inter-class",
               hatch="///", edgecolor="white", linewidth=0.0)
        ax.set_title(title.replace("--", "–"), pad=3)
        ax.set_xticks(x)
        ax.set_xticklabels(names, rotation=45, ha="right")
        ax.tick_params(length=2, width=0.6)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.margins(x=0.02)

    axes[0].set_ylabel("distance")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=2, loc="lower center", frameon=False,
               bbox_to_anchor=(0.5, -0.03), columnspacing=1.2, handlelength=1.6)
    fig.tight_layout(rect=(0, 0.06, 1, 1))

    out = ROOT / "output" / "figs"
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "similarity_suite.pdf", bbox_inches="tight")
    fig.savefig(out / "similarity_suite.png", bbox_inches="tight", dpi=300)
    for n in names:
        r = d[n]
        print(f"{n:11s} D {r['D_intra']:.3f}/{r['D_inter']:.3f} "
              f"(x{r['D_ratio_inter_over_intra']:.2f})  "
              f"En {r['En_intra']:.3f}/{r['En_inter']:.3f} "
              f"(x{r['En_ratio_inter_over_intra']:.2f})  p={r['mmd_p']:.4g}")
    print(f"wrote {out}/similarity_suite.pdf + .png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
