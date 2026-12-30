#!/usr/bin/env python3
"""Reproduction-fidelity reporting with statistics.

A small deviation of the point estimate alone does not show faithful
reproduction. This driver takes N>=5 reproduced
seed scores per (method,dataset) and the published number, then reports:
  - mean reproduced score + 95% BCa CI
  - TOST equivalence vs the published value with a PRE-REGISTERED margin
so "faithful reproduction" means "the CI lies within ±delta of published",
not "the point estimate is close".

It consumes the metrics.json files a multi-seed run already produces (e.g. from
run_ppns_sweep at ppns=1.0), grouped by (cell). Published baselines + the
equivalence margin come from a YAML registered BEFORE looking at the data.

Usage:
  python scripts/run_reproduction_fidelity.py \
      --results output/sweep_bigvul/all_results.jsonl \
      --baselines configs/published_baselines.yaml
"""
import argparse
import json
import sys
from pathlib import Path

import yaml


def load_results(path: Path):
    rows = []
    if path.suffix == ".jsonl":
        for line in path.read_text().splitlines():
            if line.strip():
                rows.append(json.loads(line))
    else:  # a directory of metrics.json
        for m in path.rglob("metrics.json"):
            rows.append(json.loads(m.read_text()))
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True,
                    help="all_results.jsonl or a dir of metrics.json")
    ap.add_argument("--baselines", required=True,
                    help="YAML: {cell: {published_f1: x, delta: y}} pre-registered")
    ap.add_argument("--metric", default="f1")
    ap.add_argument("--ppns", type=float, default=1.0,
                    help="only use runs at this ppns (balanced reproduction)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--repo-src", default=None)
    args = ap.parse_args()

    repo_src = Path(args.repo_src) if args.repo_src else (Path(__file__).resolve().parent.parent / "src")
    sys.path.insert(0, str(repo_src))
    from vulcan.framework.stats import bootstrap_ci, tost_one_sample

    rows = load_results(Path(args.results))
    baselines = yaml.safe_load(open(args.baselines))

    # group reproduced scores by cell at the requested ppns
    by_cell = {}
    for r in rows:
        if r.get("ppns") not in (None, args.ppns):
            continue
        cell = r.get("cell") or f"{r.get('model')}_{r.get('dataset')}"
        by_cell.setdefault(cell, []).append(float(r[args.metric]))

    report = {}
    print(f"{'cell':<26}{'n':>3}{'repro mean':>12}{'95% CI':>20}{'published':>10}{'±delta':>8}  verdict")
    for cell, scores in sorted(by_cell.items()):
        base = baselines.get(cell)
        point, lo, hi = bootstrap_ci(scores, confidence=0.95, n_boot=5000, seed=3407)
        entry = {"n": len(scores), "repro_mean": point, "ci": [lo, hi], "scores": scores}
        verdict = "no-baseline"
        if base and "published_f1" in base and "delta" in base:
            res = tost_one_sample(scores, delta=base["delta"], reference=base["published_f1"])
            entry.update({"published": base["published_f1"], "delta": base["delta"],
                          "equivalent": res.equivalent, "tost": str(res)})
            verdict = "FAITHFUL" if res.equivalent else "NOT-equivalent"
            pub, dl = base["published_f1"], base["delta"]
        else:
            pub, dl = float("nan"), float("nan")
        report[cell] = entry
        print(f"{cell:<26}{len(scores):>3}{point:>12.4f}   [{lo:.4f},{hi:.4f}]"
              f"{pub:>10.4f}{dl:>8.3f}  {verdict}")

    if args.out:
        Path(args.out).write_text(json.dumps(report, indent=2))
        print(f"\n[fidelity] wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
