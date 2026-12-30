#!/usr/bin/env python3
"""Generate a de-leaked dataset for the pre/post-deleakage F1 comparison.

run_leakage_audit.py QUANTIFIES leakage (e.g. Big-Vul: 38.8% test leaked from
train, 43% duplicates) but does not produce a clean dataset. This script does:
  1. drop exact duplicates within the whole corpus (keep first occurrence)
  2. remove any TEST/VAL function whose (normalized) code also appears in TRAIN
     (the cross-split leak)
  3. write the cleaned {train,val,test} to a new dataset dir
so a detector can be trained on both the original and the de-leaked data and the
F1 difference reported.

Usage:
  python scripts/generate_deleaked_splits.py \
      --data data/datasets/bigvul \
      --out  data/datasets/bigvul_deleaked
"""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd


def _load(data: Path, split: str):
    for ext in ("parquet", "csv"):
        p = data / f"{split}.{ext}"
        if p.exists():
            return pd.read_parquet(p) if ext == "parquet" else pd.read_csv(p)
    return pd.DataFrame()


def _func_col(df):
    return "processed_func" if "processed_func" in df.columns else "func"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--also-csv", action="store_true", default=True)
    ap.add_argument("--repo-src", default=None)
    args = ap.parse_args()

    repo_src = Path(args.repo_src) if args.repo_src else (Path(__file__).resolve().parent.parent / "src")
    sys.path.insert(0, str(repo_src))
    from vulcan.framework.utils.leakage_utils import exact_hash

    data = Path(args.data)
    train, val, test = (_load(data, s) for s in ("train", "val", "test"))
    if train.empty or test.empty:
        print(f"[deleak] missing splits under {data}")
        return 1
    fc = _func_col(train)
    n0 = {"train": len(train), "val": len(val), "test": len(test)}

    # normalized hash per row
    for df in (train, val, test):
        if not df.empty:
            df["_h"] = df[fc].astype(str).map(exact_hash)

    # 1. exact-dedup WITHIN train (keep first)
    train = train.drop_duplicates(subset="_h", keep="first")

    # 2. drop val/test rows whose hash appears in train (cross-split leak)
    train_hashes = set(train["_h"])
    def _strip_leak(df):
        if df.empty:
            return df, 0
        before = len(df)
        df = df[~df["_h"].isin(train_hashes)].drop_duplicates(subset="_h", keep="first")
        return df, before - len(df)
    val, n_val_leak = _strip_leak(val)
    test, n_test_leak = _strip_leak(test)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    meta = {"source": str(data), "before": n0, "after": {}, "removed": {
        "train_internal_dups": n0["train"] - len(train),
        "val_leaked_to_train": n_val_leak,
        "test_leaked_to_train": n_test_leak,
    }}
    for name, df in (("train", train), ("val", val), ("test", test)):
        df = df.drop(columns=["_h"]).reset_index(drop=True)
        df.to_parquet(out / f"{name}.parquet", index=False)
        if args.also_csv:
            df.to_csv(out / f"{name}.csv", index=False)
        meta["after"][name] = len(df)

    (out / "metadata.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))
    print(f"[deleak] test leak removed: {n_test_leak}/{n0['test']} "
          f"({n_test_leak/max(n0['test'],1)*100:.1f}%) -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
