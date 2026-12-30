#!/usr/bin/env python3
"""Plot imbalance collapse curves from sweep results.

Reads the per-run records a PPNS sweep writes (all_results.jsonl) and draws F1
versus PPNS for each (model, dataset, neg_source) group, with a 95% BCa CI band
over seeds. Multiple groups overlay so collapse can be compared across methods /
datasets / negative-source axes.

The x-axis goes from balanced (ppns=1.0, left) toward the dataset's real
imbalance (small ppns, right) — the "slide toward realism" direction. A steep
drop on the right is the collapse Chakraborty/Yang describe.

Usage:
  python scripts/plot_collapse.py --results output/sweep_bigvul/all_results.jsonl \
      --out output/sweep_bigvul/collapse.pdf --title "Big-Vul collapse"
  # combine several sweeps:
  python scripts/plot_collapse.py --results a/all_results.jsonl b/all_results.jsonl --out fig.pdf
"""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path


def load_records(paths):
    recs = []
    for p in paths:
        p = Path(p)
        if not p.exists():
            print(f"[plot] missing {p}, skipping")
            continue
        for line in p.read_text().splitlines():
            line = line.strip()
            if line:
                recs.append(json.loads(line))
    return recs


def group_key(r, by):
    parts = []
    for k in by:
        v = r.get(k)
        if v is None or (k == "neg_source" and v in (None, "all")):
            continue
        parts.append(f"{k.replace('_','')[:6]}={v}")
    return " ".join(parts) if parts else (r.get("model") or "method")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", nargs="+", required=True)
    ap.add_argument("--out", default="output/collapse.pdf")
    ap.add_argument("--title", default="Imbalance collapse (F1 vs PPNS)")
    ap.add_argument("--by", nargs="+", default=["model", "dataset", "neg_source"],
                    help="grouping keys -> one curve per distinct combination")
    ap.add_argument("--metric", default="f1")
    ap.add_argument("--metrics", nargs="+", default=None,
                    help="plot several metrics as subplots, e.g. f1 recall precision pr_auc; "
                         "crucial under imbalance — F1 can rise while precision collapses")
    ap.add_argument("--repo-src", default=None)
    args = ap.parse_args()

    repo_src = Path(args.repo_src) if args.repo_src else (Path(__file__).resolve().parent.parent / "src")
    sys.path.insert(0, str(repo_src))
    from vulcan.framework.stats import bootstrap_ci

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    recs = load_records(args.results)
    if not recs:
        print("[plot] no records found")
        return 1

    metrics = args.metrics or [args.metric]

    def collect(metric):
        # group -> ppns -> [values over seeds]
        g = defaultdict(lambda: defaultdict(list))
        for r in recs:
            if r.get("ppns") is None or metric not in r:
                continue
            g[group_key(r, args.by)][float(r["ppns"])].append(float(r[metric]))
        return g

    def draw(ax, metric, with_legend):
        g = collect(metric)
        for gname, byp in sorted(g.items()):
            ppns = sorted(byp.keys(), reverse=True)
            means, los, his = [], [], []
            for p in ppns:
                m, lo, hi = bootstrap_ci(byp[p], confidence=0.95, n_boot=2000, seed=3407)
                means.append(m); los.append(lo); his.append(hi)
            x = np.arange(len(ppns))
            ax.plot(x, means, marker="o", label=gname)
            ax.fill_between(x, los, his, alpha=0.18)
            ax.set_xticks(x); ax.set_xticklabels([f"{p:g}" for p in ppns])
        ax.set_ylabel(metric.upper())
        ax.grid(True, alpha=0.3)
        if with_legend:
            ax.legend(fontsize=7, loc="best")
        return g

    n = len(metrics)
    fig, axes = plt.subplots(n, 1, figsize=(6.4, 3.0 * n + 0.6), squeeze=False, sharex=True)
    last_groups = None
    for i, metric in enumerate(metrics):
        last_groups = draw(axes[i][0], metric, with_legend=(i == 0))
    axes[-1][0].set_xlabel("PPNS  (balanced 1.0  →  real imbalance)")
    axes[0][0].set_title(args.title)
    fig.tight_layout()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    fig.savefig(out.with_suffix(".png"), dpi=150)
    print(f"[plot] {len(last_groups)} curve(s) x {n} metric(s), {len(recs)} runs -> {out}")

    # text tables — one block per metric, so a rising F1
    # next to a falling precision is visible at a glance.
    for metric in metrics:
        print(f"\n===== {metric.upper()} =====")
        for gname, byp in sorted(collect(metric).items()):
            print(f"# {gname}")
            for p in sorted(byp, reverse=True):
                m, lo, hi = bootstrap_ci(byp[p], confidence=0.95, n_boot=2000, seed=3407)
                print(f"  ppns={p:<6} n={len(byp[p])} {metric}={m:.4f} [{lo:.4f},{hi:.4f}]")
    return 0


if __name__ == "__main__":
    sys.exit(main())
