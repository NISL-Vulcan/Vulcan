#!/usr/bin/env python3
"""Aggregate the cross-dataset transfer study into one artifact.

The PPNS-sweep driver's collapse_summary.json only aggregates the in-distribution
*validation* F1 (the `f1` key). The transfer numbers the paper reports -- target
test-set F1, ROC-AUC, PR-AUC -- live in the `test_*` keys of each per-seed
metrics.json, written by train.py's transfer bugfix. This script collects those
test_* keys across the 5 seeds of each direction (ppns=1.0) and writes mean +
95% BCa CI, so the transfer claim is auditable from a single file rather than
having to be recomputed from val-only summaries.

Reads:  output/rqb_bigvul_to_devign_fixed/*ppns1p0_seed*/metrics.json
        output/rqb_devign_to_bigvul_fixed/*ppns1p0_seed*/metrics.json
Writes: output/rqb_transfer_summary.json

Run: conda run -n vuln python scripts/aggregate_transfer.py
"""
import glob
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from vulcan.framework.stats import bootstrap_ci  # noqa: E402

DIRECTIONS = {
    "bigvul_to_devign": dict(
        dir="rqb_bigvul_to_devign_fixed",
        train="Big-Vul", test="Devign", test_pos_rate=0.456),
    "devign_to_bigvul": dict(
        dir="rqb_devign_to_bigvul_fixed",
        train="Devign", test="Big-Vul", test_pos_rate=0.053),
}
METRICS = ["test_f1", "test_roc_auc", "test_pr_auc"]


def agg(values):
    a = np.asarray([v for v in values if v is not None], dtype=float)
    m, lo, hi = bootstrap_ci(a, statistic=np.mean, confidence=0.95)
    return dict(mean=float(m), ci=[float(lo), float(hi)],
                seeds=[float(x) for x in a], n=int(a.size))


def main() -> int:
    out = {"note": ("Cross-dataset transfer: train on one corpus, "
                    "evaluate on the other's held-out TEST split at PPNS=1.0. "
                    "test_* are the authoritative transfer metrics; val_f1 is "
                    "the in-distribution validation F1 of the same runs."),
           "directions": {}}
    for name, spec in DIRECTIONS.items():
        rows = {m: [] for m in METRICS}
        val_f1 = []
        for f in sorted(glob.glob(str(ROOT / "output" / spec["dir"]
                                      / "*ppns1p0_seed*" / "metrics.json"))):
            d = json.loads(Path(f).read_text())
            for m in METRICS:
                rows[m].append(d.get(m))
            val_f1.append(d.get("f1"))
        entry = {
            "train_on": spec["train"], "test_on": spec["test"],
            "test_positive_rate": spec["test_pos_rate"],
            "val_f1": agg(val_f1),
        }
        for m in METRICS:
            entry[m] = agg(rows[m])
        out["directions"][name] = entry

    dst = ROOT / "output" / "rqb_transfer_summary.json"
    dst.write_text(json.dumps(out, indent=2))

    for name, e in out["directions"].items():
        print(f"{name:20s} "
              f"test_f1={e['test_f1']['mean']:.4f} "
              f"roc_auc={e['test_roc_auc']['mean']:.4f} "
              f"pr_auc={e['test_pr_auc']['mean']:.4f} "
              f"(val_f1={e['val_f1']['mean']:.4f}, n={e['test_f1']['n']})")
    print(f"wrote {dst}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
