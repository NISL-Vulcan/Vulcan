#!/usr/bin/env python3
"""Paper figure: reproduction fidelity as a TOST forest plot (fig:reproduction_forest,
RQ1 / Section~\\ref{sec:Answer_fo_RQ_1}).

One row per (dataset, published anchor) comparison. Each row plots the TOST
difference (reproduced F1 - published anchor) as a point with its 90% TOST
confidence interval, against a shaded +/-0.05 pre-registered equivalence band
centred at zero. A row is EQUIVALENT iff its entire 90% CI lies inside the band
(TOST logic); the verdict flips across anchors for the *same* reproduced score,
which is the point: "fidelity" is anchor/split-dependent, not a single number.

Only the four LIVE anchors are drawn. The withdrawn 0.651 Devign anchor is kept
in the artifact for audit trail (see _anchor_history) but excluded here.

Source: output/tost_reproduction_fidelity_posclass.json (reproduced test-set
vulnerable-class F1 vs published vulnerable-class anchors, i.e. same-convention
and same-split-role TOST).
Design: purple family (matches reprod_bar / fig:llm_repro), serif 7pt, print-safe.

Run:    conda run -n vuln python scripts/plot_reproduction_forest.py
Output: output/figs/reproduction_forest.{pdf,png}
"""
import json
from pathlib import Path

import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "output"

mpl.rcParams.update({
    "font.family": "serif", "font.size": 7, "axes.titlesize": 7,
    "axes.labelsize": 7, "xtick.labelsize": 6.5, "ytick.labelsize": 6.8,
    "legend.fontsize": 6.2, "axes.linewidth": 0.6, "grid.linewidth": 0.35,
    "pdf.fonttype": 42, "ps.fonttype": 42,
})

DARK = "#5e4b8b"     # deep purple: EQUIVALENT
MID = "#b07cc0"      # mid orchid: NOT equivalent
BAND = "#efe7f4"     # pale purple equivalence band
DELTA = 0.05

# top-to-bottom display order; keys into the artifact + human labels.
ROWS = [
    ("bigvul_linevul",
     "Big-Vul vs original (0.91)"),
    ("bigvul_linevul_croft_derived",
     "Big-Vul vs Croft'23 (0.835)"),
    ("devign_linevul_croft_uniqueness",
     "Devign vs Croft'23 uniqueness (0.525)"),
    ("devign_linevul_croft_consistency",
     "Devign vs Croft'23 consistency (0.596)"),
]


def main() -> int:
    d = json.loads((OUT / "tost_reproduction_fidelity_posclass.json").read_text())

    fig, ax = plt.subplots(figsize=(3.5, 2.15), dpi=200)
    ax.axvspan(-DELTA, DELTA, color=BAND, zorder=0)
    ax.axvline(0.0, ls="-", lw=0.6, color="0.55", zorder=1)
    for v in (-DELTA, DELTA):
        ax.axvline(v, ls=":", lw=0.8, color="0.4", zorder=1)

    y = np.arange(len(ROWS))[::-1]
    labels = []
    for yi, (key, lab) in zip(y, ROWS):
        r = d[key]
        diff = r["reproduced_f1_posclass"] - r["published_f1"]
        lo, hi = r["tost_ci90"]
        equiv = r["equivalent"]
        col = DARK if equiv else MID
        mark = "o" if equiv else "s"
        ax.errorbar(diff, yi, xerr=[[diff - lo], [hi - diff]], fmt=mark,
                    color=col, ecolor=col, ms=4.2, mew=0.8, elinewidth=1.0,
                    capsize=2.2, capthick=0.8, zorder=3)
        verdict = "equiv." if equiv else "not equiv."
        ax.text(hi + 0.006, yi, verdict, va="center", ha="left",
                fontsize=5.6, color=col,
                fontweight="bold" if equiv else "normal")
        labels.append(lab)

    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.set_ylim(-0.5, len(ROWS) - 0.1)
    ax.set_xlim(-0.40, 0.15)
    ax.set_xlabel("F1 difference (90% CI; $\\pm0.05$ margin)")
    ax.tick_params(length=2, width=0.6)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)

    # legend proxies
    from matplotlib.lines import Line2D
    handles = [
        Line2D([0], [0], marker="o", color=DARK, ls="none", ms=4.2,
               label="TOST equivalent"),
        Line2D([0], [0], marker="s", color=MID, ls="none", ms=4.2,
               label="not equivalent"),
    ]
    ax.legend(handles=handles, loc="upper center",
              bbox_to_anchor=(0.5, 1.13), ncol=2, frameon=False,
              handletextpad=0.3, columnspacing=1.4, borderaxespad=0.0)

    fig.tight_layout()
    out = OUT / "figs"
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "reproduction_forest.pdf", bbox_inches="tight")
    fig.savefig(out / "reproduction_forest.png", bbox_inches="tight", dpi=300)

    for key, lab in ROWS:
        r = d[key]
        print(f"  {lab:44s} diff={r['reproduced_f1_posclass']-r['published_f1']:+.4f} "
              f"90%CI={r['tost_ci90']} {'EQUIV' if r['equivalent'] else 'NOT'}")
    print(f"wrote {out}/reproduction_forest.pdf + .png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
