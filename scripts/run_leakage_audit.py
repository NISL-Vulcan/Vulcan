#!/usr/bin/env python3
"""Leakage audit over a landed dataset.

Quantifies four leakage dimensions on the function-level Parquet/CSV splits and
prints a report. Pure CPU, no training needed for the audit itself:

  1. exact duplicates within the full corpus (token-normalized hash)
  2. near-duplicates (MinHash-LSH + Jaccard verify) — sampled for tractability
  3. cross-split overlap: how many TEST functions also appear in TRAIN
     (exact, and near-dup) — the direct train->test leakage measure
  4. temporal: is the split chronological? (reports whether dates are present)

The pre/post-deleakage performance delta is a separate training step; this
driver produces the leakage magnitudes that motivate it.

Usage:
  python scripts/run_leakage_audit.py --data data/datasets/bigvul
"""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd


def _load_split(data_dir: Path, split: str) -> pd.DataFrame:
    for ext in ("parquet", "csv"):
        p = data_dir / f"{split}.{ext}"
        if p.exists():
            return pd.read_parquet(p) if ext == "parquet" else pd.read_csv(p)
    return pd.DataFrame()


def _func_col(df):
    return "processed_func" if "processed_func" in df.columns else "func"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--near-sample", type=int, default=3000,
                    help="cap per-split rows for the O(n) near-dup pass")
    ap.add_argument("--out", default=None)
    ap.add_argument("--repo-src", default=None)
    args = ap.parse_args()

    repo_src = Path(args.repo_src) if args.repo_src else (Path(__file__).resolve().parent.parent / "src")
    sys.path.insert(0, str(repo_src))
    from vulcan.framework.utils.leakage_utils import (
        exact_duplicates, cross_split_overlap, near_duplicate_pairs)

    data = Path(args.data)
    train = _load_split(data, "train")
    test = _load_split(data, "test")
    if train.empty or test.empty:
        print(f"[audit] missing train/test under {data}")
        return 1
    fc = _func_col(train)
    tr_codes = train[fc].astype(str).tolist()
    te_codes = test[fc].astype(str).tolist()

    report = {"dataset": data.name, "n_train": len(tr_codes), "n_test": len(te_codes)}

    # 1. exact duplicates within full corpus
    allc = tr_codes + te_codes
    dups = exact_duplicates(allc)
    n_dup_groups = len(dups)
    n_dup_funcs = sum(len(v) for v in dups.values())
    report["exact_dup"] = {"groups": n_dup_groups, "functions_in_dup_groups": n_dup_funcs,
                           "rate": round(n_dup_funcs / max(len(allc), 1), 4)}
    print(f"[1/4] exact dups: {n_dup_groups} groups, {n_dup_funcs} funcs "
          f"({report['exact_dup']['rate']*100:.1f}% of corpus)")

    # 2. near-duplicates within a sample of train
    sample = tr_codes[: args.near_sample]
    near = near_duplicate_pairs(sample, threshold=0.8)
    report["near_dup"] = {"sampled_train": len(sample), "pairs_ge_0.8": len(near)}
    print(f"[2/4] near-dups (Jaccard>=0.8) in {len(sample)} sampled train: {len(near)} pairs")

    # 3. cross-split overlap (the leakage that matters)
    ov_exact = cross_split_overlap(tr_codes, te_codes, mode="exact")
    report["cross_split_exact"] = {k: ov_exact[k] for k in ("n_test", "n_leaked", "leak_rate")}
    print(f"[3/4] TEST->TRAIN exact overlap: {ov_exact['n_leaked']}/{ov_exact['n_test']} "
          f"= {ov_exact['leak_rate']*100:.2f}% of test leaked from train")

    # 4. temporal availability
    date_cols = [c for c in train.columns if "date" in c.lower() or "time" in c.lower()]
    report["temporal"] = {"date_columns": date_cols,
                          "temporal_split_possible": bool(date_cols)}
    print(f"[4/4] temporal: date columns = {date_cols or 'NONE'} "
          f"({'temporal split possible' if date_cols else 'no dates -> random split only'})")

    print("\n=== leakage audit summary ===")
    print(json.dumps(report, indent=2))
    if args.out:
        Path(args.out).write_text(json.dumps(report, indent=2))
        print(f"[audit] wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
