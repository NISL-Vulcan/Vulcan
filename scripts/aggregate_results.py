#!/usr/bin/env python3
"""Cross-sweep results aggregator for the paper.

Reads one or more ``output/<sweep>/all_results.jsonl`` files (or directories,
under which every ``all_results.jsonl`` is globbed), groups the per-run records
by a configurable key tuple — default ``(model, dataset, neg_source, ppns)`` —
and for each group computes the mean plus a 95% BCa confidence interval (via the
already-validated ``vulcan.framework.stats.bootstrap_ci``) for one or more
metrics.

Two artifacts are emitted:
  1. a tidy CSV: one row per (group x metric) with mean / lo / hi / n;
  2. a markdown table printed to stdout, ready to paste into a document.

The CI is bootstrapped over the runs (typically seeds) inside each group, so a
group with a single run reports mean == lo == hi (degenerate but honest).

Usage:
  # one sweep, default grouping, F1 only
  python scripts/aggregate_results.py --results output/sweep_bigvul/all_results.jsonl

  # several sweeps + a directory, multiple metrics, custom grouping
  python scripts/aggregate_results.py \
      --results output/sweep_bigvul/all_results.jsonl output/sweep_devign/ \
      --by model dataset neg_source ppns \
      --metrics f1 recall precision pr_auc train_ips \
      --out-csv output/aggregate.csv
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

# --- repo src auto-detect (so `vulcan.*` imports resolve when run from anywhere)
repo_src = Path(__file__).resolve().parent.parent / "src"
if str(repo_src) not in sys.path:
    sys.path.insert(0, str(repo_src))


def discover_paths(inputs: Sequence[str]) -> List[Path]:
    """Expand each input into concrete ``all_results.jsonl`` files.

    A file is taken as-is; a directory is globbed (recursively) for every
    ``all_results.jsonl`` beneath it. Missing inputs are warned about, not fatal.
    """
    paths: List[Path] = []
    seen: set[Path] = set()
    for raw in inputs:
        p = Path(raw)
        if p.is_dir():
            found = sorted(p.rglob("all_results.jsonl"))
            if not found:
                print(f"[aggregate] no all_results.jsonl under dir {p}", file=sys.stderr)
            candidates = found
        elif p.is_file():
            candidates = [p]
        else:
            print(f"[aggregate] missing input {p}, skipping", file=sys.stderr)
            candidates = []
        for c in candidates:
            rc = c.resolve()
            if rc not in seen:
                seen.add(rc)
                paths.append(c)
    return paths


def load_records(paths: Sequence[Path]) -> List[Dict[str, Any]]:
    """Load all JSONL records from the given files, tolerating bad lines."""
    recs: List[Dict[str, Any]] = []
    for p in paths:
        try:
            text = p.read_text()
        except OSError as exc:  # unreadable file -> warn, keep going
            print(f"[aggregate] cannot read {p}: {exc}", file=sys.stderr)
            continue
        for ln, line in enumerate(text.splitlines(), 1):
            line = line.strip()
            if not line:
                continue
            try:
                recs.append(json.loads(line))
            except json.JSONDecodeError as exc:
                print(f"[aggregate] bad json at {p}:{ln}: {exc}", file=sys.stderr)
    return recs


def _fmt_key_part(value: Any) -> str:
    """Render a grouping value compactly (ints stay ints, floats are :g)."""
    if isinstance(value, float):
        return f"{value:g}"
    return str(value)


def group_records(
    recs: Sequence[Dict[str, Any]], by: Sequence[str]
) -> Dict[Tuple[Any, ...], List[Dict[str, Any]]]:
    """Group records by the ``by`` key tuple.

    Missing keys map to ``None`` so heterogeneous sweeps still aggregate; ppns
    is coerced to float so 1 and 1.0 land in the same bucket.
    """
    groups: Dict[Tuple[Any, ...], List[Dict[str, Any]]] = defaultdict(list)
    for r in recs:
        key: List[Any] = []
        for k in by:
            v = r.get(k)
            if k == "ppns" and v is not None:
                try:
                    v = float(v)
                except (TypeError, ValueError):
                    pass
            key.append(v)
        groups[tuple(key)].append(r)
    return groups


def collect_metric(
    rows: Sequence[Dict[str, Any]], metric: str
) -> List[float]:
    """Pull finite numeric values of ``metric`` from a group's records."""
    import numpy as np

    vals: List[float] = []
    for r in rows:
        if metric not in r or r[metric] is None:
            continue
        try:
            x = float(r[metric])
        except (TypeError, ValueError):
            continue
        if np.isfinite(x):
            vals.append(x)
    return vals


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Aggregate sweep runs into mean + 95% BCa CI per group x metric.",
    )
    ap.add_argument(
        "--results",
        nargs="+",
        required=True,
        help="all_results.jsonl files and/or directories to glob for them",
    )
    ap.add_argument(
        "--by",
        nargs="+",
        default=["model", "dataset", "neg_source", "ppns"],
        help="grouping keys (default: model dataset neg_source ppns)",
    )
    ap.add_argument(
        "--metrics",
        nargs="+",
        default=["f1"],
        help="metrics to aggregate (e.g. f1 recall precision pr_auc train_ips)",
    )
    ap.add_argument(
        "--out-csv",
        default="output/aggregate.csv",
        help="tidy CSV output path (one row per group x metric)",
    )
    ap.add_argument("--confidence", type=float, default=0.95, help="CI level")
    ap.add_argument("--n-boot", type=int, default=10000, help="bootstrap resamples")
    ap.add_argument("--seed", type=int, default=3407, help="bootstrap RNG seed")
    args = ap.parse_args(argv)

    from vulcan.framework.stats import bootstrap_ci

    paths = discover_paths(args.results)
    if not paths:
        print("[aggregate] no input files resolved", file=sys.stderr)
        return 1

    recs = load_records(paths)
    if not recs:
        print("[aggregate] no records loaded", file=sys.stderr)
        return 1

    groups = group_records(recs, args.by)

    # Build tidy rows: one per (group, metric).
    header = list(args.by) + ["metric", "mean", "lo", "hi", "n"]
    out_rows: List[Dict[str, Any]] = []
    for key in sorted(groups, key=lambda k: tuple("" if x is None else str(x) for x in k)):
        rows = groups[key]
        keymap = dict(zip(args.by, key))
        for metric in args.metrics:
            vals = collect_metric(rows, metric)
            n = len(vals)
            if n == 0:
                continue  # metric absent for this group
            if n == 1:
                mean = lo = hi = vals[0]
            else:
                try:
                    mean, lo, hi = bootstrap_ci(
                        vals,
                        confidence=args.confidence,
                        n_boot=args.n_boot,
                        method="bca",
                        seed=args.seed,
                    )
                except Exception as exc:  # degenerate sample (e.g. zero variance)
                    print(
                        f"[aggregate] bootstrap failed for {key}/{metric} "
                        f"(n={n}): {exc}; falling back to mean only",
                        file=sys.stderr,
                    )
                    import numpy as np

                    mean = float(np.mean(vals))
                    lo = hi = mean
            row: Dict[str, Any] = dict(keymap)
            row.update(metric=metric, mean=mean, lo=lo, hi=hi, n=n)
            out_rows.append(row)

    if not out_rows:
        print("[aggregate] no (group x metric) rows produced", file=sys.stderr)
        return 1

    # (1) tidy CSV
    import csv

    out_csv = Path(args.out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=header)
        writer.writeheader()
        for row in out_rows:
            out = {k: row.get(k) for k in header}
            for fld in ("mean", "lo", "hi"):
                if out[fld] is not None:
                    out[fld] = f"{out[fld]:.6f}"
            writer.writerow(out)

    # (2) markdown table to stdout (mean [lo, hi] cells, group columns first)
    md_header = list(args.by) + ["metric", "mean", "95% CI", "n"]
    lines = [
        "| " + " | ".join(md_header) + " |",
        "| " + " | ".join("---" for _ in md_header) + " |",
    ]
    for row in out_rows:
        cells = [_fmt_key_part(row.get(k)) if row.get(k) is not None else "" for k in args.by]
        cells.append(str(row["metric"]))
        cells.append(f"{row['mean']:.4f}")
        cells.append(f"[{row['lo']:.4f}, {row['hi']:.4f}]")
        cells.append(str(row["n"]))
        lines.append("| " + " | ".join(cells) + " |")
    print("\n".join(lines))

    print(
        f"\n[aggregate] {len(recs)} runs -> {len(groups)} groups "
        f"-> {len(out_rows)} rows over metrics={args.metrics}; CSV: {out_csv}",
        file=sys.stderr,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
