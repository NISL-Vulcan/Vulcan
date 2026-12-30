#!/usr/bin/env python3
"""Paper figure: F1 across the PPNS sweep (paper figure).

Two panels (Big-Vul | Devign), three series each:
  - LineVul, class-weighted loss (n=5)  — solid, circle
  - LineVul, naive cross-entropy (n=3)  — dashed, open triangle (collapse arm)
  - ReGVD GNN (n=5)                     — dash-dot, square

Design notes (print-safe): series identity is triple-encoded (color from the
Okabe--Ito colorblind-safe set + line style + marker), one shared y-axis across
panels, recessive grid, 95% BCa CIs as error bars (consistent with the paper's
statistics), dotted vertical line at each dataset's native positive rate.

Inputs: output/_stats_inputs/<name>.json (fallback output/<name>/collapse_summary.json).
Run:    conda run -n vuln python scripts/plot_ppns_sweep.py
Output: output/figs/ppns_sweep.{pdf,png}
"""
import json
import sys
from pathlib import Path

import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from vulcan.framework.stats import bootstrap_ci  # noqa: E402

PPNS = [1.0, 0.5, 0.2, 0.1, 0.05]

mpl.rcParams.update({
    "font.family": "serif",
    "font.size": 7,
    "axes.titlesize": 7,
    "axes.labelsize": 7,
    "xtick.labelsize": 6.5,
    "ytick.labelsize": 6.5,
    "legend.fontsize": 6.2,
    "axes.linewidth": 0.6,
    "grid.linewidth": 0.35,
    "lines.linewidth": 1.2,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

# Okabe–Ito (colorblind-safe); identity is also carried by line style + marker.
STYLE = {
    "weighted": dict(color="#0072B2", ls="-",  marker="o", mfc="#0072B2",
                     label="LineVul, class-weighted ($n{=}5$)"),
    "naive":    dict(color="#D55E00", ls="--", marker="^", mfc="none",
                     label="LineVul, naive CE ($n{=}3$)"),
    "gnn":      dict(color="#009E73", ls="-.", marker="s", mfc="#009E73",
                     label="ReGVD GNN ($n{=}5$)"),
}


def load_rows(name: str):
    for p in (ROOT / "output" / "_stats_inputs" / f"{name}.json",
              ROOT / "output" / name / "collapse_summary.json"):
        if p.exists():
            d = json.loads(p.read_text())
            if isinstance(d, dict):
                for v in d.values():
                    if isinstance(v, list):
                        return v
            return d
    raise FileNotFoundError(name)


def series(name: str):
    rows = {float(r["ppns"]): [float(x) for x in r["f1s"]] for r in load_rows(name)}
    means, lo, hi = [], [], []
    for p in PPNS:
        f1s = np.asarray(rows[p])
        m, l, h = bootstrap_ci(f1s, statistic=np.mean, confidence=0.95)
        means.append(m), lo.append(l), hi.append(h)
    return np.array(means), np.array(lo), np.array(hi)


PV_TAGS = ["ppns1p0", "ppns0p5", "ppns0p2", "ppns0p1", "ppns0p05", "native"]


def primevul_series(model: str):
    """Per-seed test macro-F1 of the PrimeVul runs (time split), five ratios plus the native arm."""
    base = ROOT / "output" / "runs" / "core1" / "primevul" / model
    means, lo, hi = [], [], []
    for tag in PV_TAGS:
        f1s = np.asarray([json.loads(f.read_text())["test_f1"] for f in sorted(base.glob(f"{tag}_seed*/metrics.json"))])
        assert len(f1s) == 5, (model, tag, len(f1s))
        m, l, h = bootstrap_ci(f1s, statistic=np.mean, confidence=0.95)
        means.append(m), lo.append(l), hi.append(h)
    return np.array(means), np.array(lo), np.array(hi)


def native_x(pos_frac: float) -> float:
    """Map a native positive fraction to categorical-axis position via
    log-interpolation between the two neighbouring PPNS ticks."""
    ppns = pos_frac / (1.0 - pos_frac)
    for i in range(len(PPNS) - 1):
        a, b = PPNS[i], PPNS[i + 1]
        if b <= ppns <= a:
            frac = (np.log(a) - np.log(ppns)) / (np.log(a) - np.log(b))
            return i + frac
    return 0.0 if ppns > PPNS[0] else len(PPNS) - 1


PANELS = [
    ("Big-Vul (validation)", 0.05, "top",
     dict(weighted="sweep_bigvul_wfull", naive="sweep_bigvul_unweighted",
          gnn="regvd_collapse")),
    ("Devign (validation)", 0.456, "bottom",
     dict(weighted="sweep_devign_wfull", naive="sweep_devign_unweighted",
          gnn="regvd_collapse_devign")),
]


def main() -> int:
    fig, axes = plt.subplots(1, 3, figsize=(3.5, 2.15), sharey=True, dpi=200,
                             gridspec_kw=dict(width_ratios=[5, 5, 6]))
    x = np.arange(len(PPNS))

    for ax, (title, native_frac, nlab_pos, srcs) in zip(axes[:2], PANELS):
        ax.grid(axis="y", color="0.88", zorder=0)
        ax.set_axisbelow(True)
        for key in ("weighted", "naive", "gnn"):
            m, lo, hi = series(srcs[key])
            st = STYLE[key]
            ax.errorbar(x, m, yerr=[m - lo, hi - m], capsize=1.4,
                        elinewidth=0.6, capthick=0.6, ms=3.2, mew=0.8,
                        zorder=3, **st)
            print(f"{title.split(' (')[0]:8s} {key:8s} " +
                  " ".join(f"{v:.3f}" for v in m))
        nx = native_x(native_frac)
        ax.axvline(nx, ls=":", lw=0.8, color="0.35", zorder=1)
        if nlab_pos == "top":
            ax.text(nx - 0.08, 0.905, "native", rotation=90, fontsize=5.8,
                    color="0.35", ha="right", va="top")
        else:
            ax.text(nx + 0.08, 0.315, "native", rotation=90, fontsize=5.8,
                    color="0.35", ha="left", va="bottom")
        ax.set_title(title, pad=3)
        ax.set_xticks(x)
        ax.set_xticklabels(["1", ".5", ".2", ".1", ".05"])
        ax.tick_params(length=2, width=0.6)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)

    ax = axes[2]
    ax.grid(axis="y", color="0.88", zorder=0)
    ax.set_axisbelow(True)
    xp = np.arange(len(PV_TAGS))
    for key, model in (("weighted", "linevul"), ("gnn", "regvd")):
        m, lo, hi = primevul_series(model)
        st = {k: v for k, v in STYLE[key].items() if k != "label"}
        ax.errorbar(xp, m, yerr=[m - lo, hi - m], capsize=1.4, elinewidth=0.6, capthick=0.6,
                    ms=3.2, mew=0.8, zorder=3, **st)
        print(f"PrimeVul {key:8s} " + " ".join(f"{v:.3f}" for v in m))
    ax.axvline(len(PV_TAGS) - 1, ls=":", lw=0.8, color="0.35", zorder=1)
    ax.set_title("PrimeVul (test)", pad=3)
    ax.set_xticks(xp)
    ax.set_xticklabels(["1", ".5", ".2", ".1", ".05", "nat."])
    ax.tick_params(length=2, width=0.6)
    for s_ in ("top", "right"):
        ax.spines[s_].set_visible(False)
    axes[0].set_ylabel("macro-F1")
    axes[0].set_ylim(0.30, 0.92)
    axes[0].annotate("collapse\n(recall $=$ 0.5)", xy=(2.95, 0.478),
                     xytext=(0.75, 0.365), fontsize=5.8, color="0.3",
                     arrowprops=dict(arrowstyle="-", lw=0.5, color="0.5"))
    fig.supxlabel("Training ratio PPNS (balanced $\\rightarrow$ imbalanced)",
                  fontsize=7, y=0.115)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=3, loc="lower center", frameon=False,
               bbox_to_anchor=(0.5, -0.015), columnspacing=1.0,
               handlelength=1.8, handletextpad=0.4)
    fig.tight_layout(rect=(0, 0.07, 1, 1))

    out = ROOT / "output" / "figs"
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "ppns_sweep.pdf", bbox_inches="tight")
    fig.savefig(out / "ppns_sweep.png", bbox_inches="tight", dpi=300)
    print(f"wrote {out}/ppns_sweep.pdf + .png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
