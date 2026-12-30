#!/usr/bin/env python3
"""Paper figure: single-technique efficiency ablation (fig:efficiency_ablation,
Section~\\ref{sec:expr_results_perf}); replaces the bundled-speedup figure.

One horizontal bar per optimization technique, showing throughput speedup vs a
clean baseline (LineVul on Big-Vul, n=3, RTX 5090). The baseline line at 1.0x
makes the sign of each effect visible: mixed precision alone is the ceiling
(2.73x); stacking TF32 on it adds nothing (2.72x, AMP already uses tensor
cores) and torch.compile drags it DOWN (amp+compile 1.81x); async loading is
neutral, gradient checkpointing regresses below 1.0x, and enabling everything
reaches only 1.34x: no combination exceeds AMP alone.

Source: output/efficiency_ablation_summary.json (end_to_end = u13d 18-cell
superset; ips_mean, ci, speedup, n). The compile cells' 3-epoch fair-window re-check (compile's
one-time graph-compile cost amortized) lives in output/u13c_compile3ep/ and is
reported in the text; it confirms amp+compile (2.18x) still trails amp (2.78x).
Design: Okabe--Ito, serif 7pt, 95% CI whiskers, 1.0x reference line, print-safe.

Run:    conda run -n vuln python scripts/plot_efficiency_ablation.py
Output: output/figs/efficiency_ablation.{pdf,png}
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

# Purple family, aligned to the paper's other result figures (reprod_bar,
# model_metrics). Deep purple marks the effective accelerator, mid orchid the
# bundle, neutral grey the baseline/no-op arms; position relative to the
# baseline line (not colour) carries the regression of gradient checkpointing.
DARK, MID, GREY = "#5e4b8b", "#b07cc0", "#9a9a9a"

# display order (top -> bottom): best accelerator first. DARK = the ceiling
# (AMP); MID = stacking attempts that do not beat it; GREY = neutral/baseline/
# regressive. Position vs the 1.0x line carries the sign.
ARMS = [
    ("amp_fused_sdpa_pin", "AMP $+$ fused $+$ SDPA $+$ pin", MID),
    ("amp_fused", "AMP $+$ fused", MID),
    ("amp", "Mixed precision (AMP)", DARK),
    ("amp_tf32", "AMP $+$ TF32", MID),
    ("tf32", "TF32 only", GREY),
    ("all", "All techniques", MID),
    ("async", "Async data loading", GREY),
    ("clean", "Baseline (none)", GREY),
    ("grad_ckpt", "Gradient checkpointing", GREY),
]


def main() -> int:
    # Reconciled end-to-end ablation (the 18-cell u13d superset), so the figure
    # shows every arm the results text cites (incl. fused/SDPA/pinned stack).
    d = json.loads((OUT / "efficiency_ablation_summary.json").read_text())["end_to_end"]
    base = d["clean"]["ips_mean"]

    labels, speed, lo, hi, colors = [], [], [], [], []
    for key, lab, col in ARMS:
        r = d[key]
        s = r["speedup_vs_clean"]
        # convert the IPS CI into a speedup CI
        clo, chi = r["ci"][0] / base, r["ci"][1] / base
        labels.append(lab)
        speed.append(s)
        lo.append(s - clo)
        hi.append(chi - s)
        colors.append(col)

    y = np.arange(len(labels))[::-1]  # first arm on top

    fig, ax = plt.subplots(figsize=(3.5, 2.85), dpi=200)
    ax.grid(axis="x", color="0.88", zorder=0)
    ax.set_axisbelow(True)

    ax.barh(y, speed, height=0.62, color=colors, zorder=3,
            xerr=[lo, hi], error_kw=dict(ecolor="0.25", elinewidth=0.7,
                                         capsize=1.8, capthick=0.7))
    ax.axvline(1.0, ls="--", lw=0.8, color="0.35", zorder=2)
    ax.text(1.0, len(labels) - 0.35, "baseline", fontsize=5.8, color="0.35",
            ha="center", va="bottom")

    # value labels at bar ends
    for yi, s, h in zip(y, speed, hi):
        ax.text(s + h + 0.06, yi, f"{s:.2f}$\\times$", va="center",
                ha="left", fontsize=6.2, color="0.2")

    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.set_xlabel("throughput speedup vs. baseline ($n{=}3$, 95% CI)")
    ax.set_xlim(0, 3.35)
    ax.tick_params(length=2, width=0.6)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)

    fig.tight_layout()
    outdir = OUT / "figs"
    outdir.mkdir(parents=True, exist_ok=True)
    fig.savefig(outdir / "efficiency_ablation.pdf", bbox_inches="tight")
    fig.savefig(outdir / "efficiency_ablation.png", bbox_inches="tight", dpi=300)

    for (key, lab, _), s, l, h in zip(ARMS, speed, lo, hi):
        print(f"  {lab:26s} {s:.3f}x  IPS {d[key]['ips_mean']:.1f} "
              f"CI[{d[key]['ci'][0]:.1f},{d[key]['ci'][1]:.1f}]")
    print(f"wrote {outdir}/efficiency_ablation.pdf + .png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
