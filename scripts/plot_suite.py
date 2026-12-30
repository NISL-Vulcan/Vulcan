#!/usr/bin/env python3
"""Figures for the paper beyond the collapse curve.

Three self-contained plot kinds, selected with ``--kind``:

  leakage   bar chart of the leakage magnitudes a single audit run produces
            (run_leakage_audit.py -> output/leakage/<ds>_audit.json): exact-dup
            rate, cross-split TEST->TRAIN exact leak rate, and near-dup pair
            count. Motivates the de-leakage step in RQ on leakage.

  ablation  grouped/ordered bar of true train_ips per engineering cell
            (clean/amp/async/compile/grad_ckpt/all) with 95% BCa CIs over
            seeds, annotated with the speedup vs the clean baseline. Reads an
            ablation all_ips.jsonl whose records carry 'cell' and 'train_ips'.

  negsource F1 vs PPNS, one line+CI band per negative-sampling source, from a
            u8 sweep all_results.jsonl (records carry neg_source, ppns, f1).
            Shows whether the imbalance collapse depends on where negatives
            come from.

Each kind writes both a PDF (vector, for the paper) and a sibling PNG.

Usage:
  python scripts/plot_suite.py --kind leakage \
      --in output/leakage/bigvul_audit.json \
      --out output/leakage/bigvul_leakage.pdf --title "Big-Vul leakage"

  python scripts/plot_suite.py --kind ablation \
      --in output/ablation/all_ips.jsonl \
      --out output/ablation/ips.pdf --title "Engineering ablation (IPS)"

  python scripts/plot_suite.py --kind negsource \
      --in output/sweep_u8/all_results.jsonl \
      --out output/sweep_u8/negsource.pdf --title "Collapse by negative source"
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

# repo_src auto-detect so vulcan.framework.* is importable without an editable install.
REPO_SRC = Path(__file__).resolve().parent.parent / "src"
if str(REPO_SRC) not in sys.path:
    sys.path.insert(0, str(REPO_SRC))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from vulcan.framework.stats import bootstrap_ci  # noqa: E402

# Canonical engineering-cell order (matches run_ablation_sweep.py CELLS).
CELL_ORDER = ["clean", "amp", "async", "compile", "grad_ckpt", "all"]


# --------------------------------------------------------------------------- io
def _load_json(path: Path) -> Dict[str, Any]:
    """Read a single JSON object (leakage audit report)."""
    return json.loads(path.read_text())


def _load_jsonl(path: Path) -> List[Dict[str, Any]]:
    """Read one JSON record per non-blank line (sweep / ablation logs)."""
    recs: List[Dict[str, Any]] = []
    for line in path.read_text().splitlines():
        line = line.strip()
        if line:
            recs.append(json.loads(line))
    return recs


def _save(fig: plt.Figure, out: Path) -> None:
    """Persist a figure as PDF + sibling PNG, creating parents as needed."""
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    fig.savefig(out.with_suffix(".png"), dpi=150)
    print(f"[plot_suite] wrote {out} (+ {out.with_suffix('.png').name})")


# ---------------------------------------------------------------------- leakage
def plot_leakage(report: Dict[str, Any], out: Path, title: str) -> None:
    """Bar chart of the leakage magnitudes from one audit JSON.

    Pulls exact_dup.rate and cross_split_exact.leak_rate (both fractions, shown
    as percentages on a left axis) plus near_dup.pairs_ge_0.8 (a raw count, on a
    right axis since its scale is unrelated). Missing fields degrade gracefully
    rather than crashing.
    """
    exact = report.get("exact_dup", {}) or {}
    cross = report.get("cross_split_exact", {}) or {}
    near = report.get("near_dup", {}) or {}

    exact_rate = float(exact.get("rate", 0.0)) * 100.0
    leak_rate = float(cross.get("leak_rate", 0.0)) * 100.0
    near_pairs = int(near.get("pairs_ge_0.8", near.get("pairs", 0)) or 0)

    ds = report.get("dataset", "")
    fig, ax = plt.subplots(figsize=(6.2, 4.0))

    # Two rate bars on the percentage axis.
    rate_labels = ["exact dup\n(% corpus)", "cross-split leak\n(% test)"]
    rate_vals = [exact_rate, leak_rate]
    xs = np.arange(len(rate_labels))
    bars = ax.bar(xs, rate_vals, width=0.55, color=["#4C72B0", "#C44E52"])
    ax.set_xticks(list(xs) + [len(rate_labels)])
    ax.set_xticklabels(rate_labels + ["near-dup pairs\n(Jaccard>=0.8)"])
    ax.set_ylabel("leakage rate (%)")
    ax.set_ylim(0, max(rate_vals + [1.0]) * 1.25)
    for b, v in zip(bars, rate_vals):
        ax.annotate(f"{v:.2f}%", (b.get_x() + b.get_width() / 2, v),
                    ha="center", va="bottom", fontsize=9)

    # Near-dup count on a twin axis (different unit -> different scale).
    ax2 = ax.twinx()
    nb = ax2.bar([len(rate_labels)], [near_pairs], width=0.55, color="#55A868")
    ax2.set_ylabel("near-dup pair count")
    ax2.set_ylim(0, max(near_pairs, 1) * 1.25)
    for b in nb:
        ax2.annotate(f"{near_pairs}", (b.get_x() + b.get_width() / 2, near_pairs),
                     ha="center", va="bottom", fontsize=9)

    sub = f"  (n_train={report.get('n_train', '?')}, n_test={report.get('n_test', '?')})"
    ax.set_title((title or f"Leakage audit — {ds}") + sub, fontsize=10)
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    _save(fig, out)

    print(f"[leakage] {ds}: exact={exact_rate:.2f}%  cross-split={leak_rate:.2f}%  "
          f"near-dup pairs={near_pairs}")


# --------------------------------------------------------------------- ablation
def plot_ablation(recs: Sequence[Dict[str, Any]], out: Path, title: str) -> None:
    """Ordered bar of mean train_ips per cell with 95% BCa CIs and speedups.

    Cells are drawn in CELL_ORDER (any extra cells appended after), 'clean' is
    the baseline against which each bar's speedup annotation is computed.
    """
    by_cell: Dict[str, List[float]] = defaultdict(list)
    for r in recs:
        cell = r.get("cell")
        ips = r.get("train_ips")
        if cell is None or ips is None:
            continue
        try:
            by_cell[cell].append(float(ips))
        except (TypeError, ValueError):
            continue
    if not by_cell:
        raise ValueError("no usable (cell, train_ips) records in ablation log")

    cells = [c for c in CELL_ORDER if c in by_cell]
    cells += [c for c in sorted(by_cell) if c not in cells]

    means: List[float] = []
    los: List[float] = []
    his: List[float] = []
    ns: List[int] = []
    for c in cells:
        vals = by_cell[c]
        m, lo, hi = bootstrap_ci(vals, confidence=0.95, n_boot=10000, seed=3407)
        means.append(m)
        los.append(lo)
        his.append(hi)
        ns.append(len(vals))

    clean_ips = means[cells.index("clean")] if "clean" in cells else None

    fig, ax = plt.subplots(figsize=(7.0, 4.2))
    x = np.arange(len(cells))
    # Asymmetric error bars from the BCa interval (clamped to be non-negative).
    yerr = np.array([
        [max(m - lo, 0.0) for m, lo in zip(means, los)],
        [max(hi - m, 0.0) for m, hi in zip(means, his)],
    ])
    colors = ["#888888" if c == "clean" else "#4C72B0" for c in cells]
    if "all" in cells:
        colors[cells.index("all")] = "#DD8452"
    bars = ax.bar(x, means, yerr=yerr, width=0.62, color=colors, capsize=4)

    top = max(his) if his else 1.0
    for c, b, m, n in zip(cells, bars, means, ns):
        speed = f"{m / clean_ips:.2f}x" if clean_ips else ""
        label = f"{m:.0f}\n{speed}".rstrip()
        ax.annotate(label, (b.get_x() + b.get_width() / 2, m),
                    ha="center", va="bottom", fontsize=8,
                    xytext=(0, 6), textcoords="offset points")

    ax.set_xticks(x)
    ax.set_xticklabels([f"{c}\n(n={n})" for c, n in zip(cells, ns)])
    ax.set_ylabel("train throughput (items/sec)")
    ax.set_ylim(0, top * 1.18)
    ax.set_title(title or "Engineering ablation — train_ips per technique", fontsize=11)
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    _save(fig, out)

    print("[ablation] per-cell IPS (speedup vs clean):")
    for c, m, lo, hi, n in zip(cells, means, los, his, ns):
        rel = f"  {m / clean_ips:.2f}x" if clean_ips else ""
        print(f"  {c:<10} n={n} IPS={m:8.1f} CI=[{lo:.1f},{hi:.1f}]{rel}")


# -------------------------------------------------------------------- negsource
def plot_negsource(recs: Sequence[Dict[str, Any]], out: Path, title: str) -> None:
    """F1 vs PPNS, one line+CI band per neg_source.

    x is ordered from balanced (large ppns) toward real imbalance (small ppns),
    matching plot_collapse.py's "slide toward realism" convention.
    """
    # neg_source -> ppns -> [f1 over seeds]
    by_src: Dict[str, Dict[float, List[float]]] = defaultdict(lambda: defaultdict(list))
    for r in recs:
        src = r.get("neg_source")
        ppns = r.get("ppns")
        f1 = r.get("f1")
        if src is None or ppns is None or f1 is None:
            continue
        try:
            by_src[str(src)][float(ppns)].append(float(f1))
        except (TypeError, ValueError):
            continue
    if not by_src:
        raise ValueError("no usable (neg_source, ppns, f1) records in sweep log")

    # Shared, descending ppns axis across all sources (balanced -> realistic).
    all_ppns = sorted({p for byp in by_src.values() for p in byp}, reverse=True)
    pos = {p: i for i, p in enumerate(all_ppns)}

    fig, ax = plt.subplots(figsize=(7.0, 4.4))
    for src, byp in sorted(by_src.items()):
        ppns = sorted(byp.keys(), reverse=True)
        xs, means, los, his = [], [], [], []
        for p in ppns:
            m, lo, hi = bootstrap_ci(byp[p], confidence=0.95, n_boot=10000, seed=3407)
            xs.append(pos[p])
            means.append(m)
            los.append(lo)
            his.append(hi)
        ax.plot(xs, means, marker="o", label=src)
        ax.fill_between(xs, los, his, alpha=0.18)

    ax.set_xticks(range(len(all_ppns)))
    ax.set_xticklabels([f"{p:g}" for p in all_ppns])
    ax.set_xlabel("PPNS  (balanced 1.0  ->  real imbalance)")
    ax.set_ylabel("F1")
    ax.set_title(title or "Imbalance collapse by negative source", fontsize=11)
    ax.grid(True, alpha=0.3)
    ax.legend(title="neg_source", fontsize=8, loc="best")
    fig.tight_layout()
    _save(fig, out)

    print("[negsource] F1 vs PPNS per source:")
    for src, byp in sorted(by_src.items()):
        print(f"# {src}")
        for p in sorted(byp, reverse=True):
            m, lo, hi = bootstrap_ci(byp[p], confidence=0.95, n_boot=10000, seed=3407)
            print(f"  ppns={p:<6} n={len(byp[p])} f1={m:.4f} [{lo:.4f},{hi:.4f}]")


# -------------------------------------------------------------------------- cli
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kind", required=True, choices=["leakage", "ablation", "negsource"],
                    help="which figure to render")
    ap.add_argument("--in", dest="inp", required=True,
                    help="input json (leakage) or jsonl (ablation / negsource)")
    ap.add_argument("--out", required=True, help="output PDF path (PNG written alongside)")
    ap.add_argument("--title", default="", help="figure title (sensible default per kind)")
    args = ap.parse_args()

    inp = Path(args.inp)
    out = Path(args.out)
    if not inp.exists():
        print(f"[plot_suite] input not found: {inp}")
        return 1

    try:
        if args.kind == "leakage":
            plot_leakage(_load_json(inp), out, args.title)
        elif args.kind == "ablation":
            plot_ablation(_load_jsonl(inp), out, args.title)
        else:  # negsource
            plot_negsource(_load_jsonl(inp), out, args.title)
    except (ValueError, KeyError, json.JSONDecodeError) as e:
        print(f"[plot_suite] {args.kind} failed: {e}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
