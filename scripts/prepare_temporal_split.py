#!/usr/bin/env python3
"""Build a temporal (chronological) split of Big-Vul.

Does a detector degrade on newer samples? Answering this needs a chronological split (train on older, test on newer)
instead of a random one. Big-Vul has no date column, BUT its `CVE ID` encodes
the year (CVE-YYYY-NNNN), which 93% of rows carry — a clean temporal signal with
no external data needed.

This script pools all Big-Vul splits, extracts the CVE year, sorts
chronologically, and writes a temporal {train,val,test} split (oldest->train,
newest->test) to a new dataset dir. Rows without a parseable year go to the
train portion (treated as oldest) so they never leak into the future test set.

Usage:
  python scripts/prepare_temporal_split.py \
      --data data/datasets/bigvul \
      --out  data/datasets/bigvul_temporal
"""
import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

_CVE_YEAR = re.compile(r"CVE-(\d{4})-")


def _load_all(data: Path) -> pd.DataFrame:
    frames = []
    for split in ("train", "val", "test"):
        for ext in ("parquet", "csv"):
            p = data / f"{split}.{ext}"
            if p.exists():
                frames.append(pd.read_parquet(p) if ext == "parquet" else pd.read_csv(p))
                break
    if not frames:
        raise FileNotFoundError(f"no splits under {data}")
    return pd.concat(frames, ignore_index=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cve-col", default="CVE ID")
    ap.add_argument("--train-frac", type=float, default=0.8)
    ap.add_argument("--val-frac", type=float, default=0.1)
    ap.add_argument("--also-csv", action="store_true", default=True)
    # A temporal split alone doesn't prove a timing effect — you need a
    # MATCHED random-split control with the SAME pool and SAME split sizes, so the
    # only difference between the two arms is chronological-vs-random ordering.
    # --mode random produces exactly that control (shuffle instead of year-sort).
    # commit_group = random split in which every function of one
    # fix commit lands in the same split (no sibling functions of a vulnerability across
    # train/test); cut points snap to the nearest commit boundary.
    ap.add_argument("--mode", choices=["temporal", "random", "commit_group"], default="temporal")
    ap.add_argument("--seed", type=int, default=3407, help="shuffle seed for --mode random/commit_group")
    ap.add_argument("--group-col", default="commit_id")
    ap.add_argument("--match-source-sizes", action="store_true",
                    help="use the source train/val sizes instead of --train-frac/--val-frac")
    args = ap.parse_args()

    df = _load_all(Path(args.data))
    n0 = len(df)

    if args.cve_col in df.columns:
        years = df[args.cve_col].astype(str).str.extract(_CVE_YEAR, expand=False)
        # missing year -> "0000" so it sorts oldest (into train), never into test
        df["_year"] = years.fillna("0000").astype(str)
        n_year = (years.notna()).sum()
        print(f"[{args.mode}] year parsed for {n_year}/{n0} rows "
              f"({df['_year'][df['_year']!='0000'].min()}..{df['_year'].max()})")
    elif args.mode == "temporal":
        print(f"[temporal] no '{args.cve_col}' column; cannot build temporal split")
        return 1
    else:
        df["_year"] = "n/a"

    if args.mode == "temporal":
        df = df.sort_values("_year", kind="stable").reset_index(drop=True)
    elif args.mode == "random":
        # matched random control: identical pool + sizes, random order
        df = df.sample(frac=1.0, random_state=args.seed).reset_index(drop=True)
    else:
        # Label-stratified grouped assignment: StratifiedGroupKFold with 1/test_frac folds;
        # fold 0 -> test, fold 1 -> val, the rest -> train. Multi-function vulnerable commits
        # are lumpy, so a plain shuffle over commits drifts the per-split positive rate.
        from sklearn.model_selection import StratifiedGroupKFold
        g = df[args.group_col].astype(str)
        bad = df[args.group_col].isna() | g.isin(["", "nan", "None"])
        g = g.where(~bad, "__row" + pd.Series(range(n0), index=df.index).astype(str))
        k = int(round(1.0 / (1.0 - args.train_frac - args.val_frac)))
        fold = np.empty(n0, dtype=int)
        sgkf = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=args.seed)
        for f, (_, idx) in enumerate(sgkf.split(df, df["target"], groups=g)):
            fold[idx] = f
        df["_grank"] = np.where(fold == 0, 2, np.where(fold == 1, 1, 0))   # train, val, test order
        df = df.sort_values("_grank", kind="stable").reset_index(drop=True)

    if args.match_source_sizes:
        src = Path(args.data)
        sizes = [len(pd.read_parquet(src / f"{s}.parquet")) for s in ("train", "val")]
        n_tr, n_val = sizes
    else:
        n_tr = int(n0 * args.train_frac)
        n_val = int(n0 * args.val_frac)
    if args.mode == "commit_group":
        gr = df["_grank"].to_numpy()
        n_tr, n_val = int((gr == 0).sum()), int((gr == 1).sum())
        df = df.drop(columns=["_grank"])
    splits = {
        "train": df.iloc[:n_tr],
        "val": df.iloc[n_tr:n_tr + n_val],
        "test": df.iloc[n_tr + n_val:],
    }

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    split_kind = {"temporal": "temporal_by_cve_year", "random": f"random_matched_seed{args.seed}",
                  "commit_group": f"commit_grouped_random_seed{args.seed}"}[args.mode]
    meta = {"source": str(args.data), "n_total": n0, "split": split_kind,
            "mode": args.mode, "seed": args.seed if args.mode != "temporal" else None,
            "splits": {}, "year_boundaries": {}}
    for name, part in splits.items():
        yrs = splits[name]["_year"]
        part = part.drop(columns=["_year"]).reset_index(drop=True)
        part.to_parquet(out / f"{name}.parquet", index=False)
        if args.also_csv:
            part.to_csv(out / f"{name}.csv", index=False)
        meta["splits"][name] = int(len(part))
        # record the year span of each split in BOTH modes: for random this should
        # show train/test overlapping year ranges (the whole point of the control)
        meta["year_boundaries"][name] = [str(yrs.min()), str(yrs.max())]
        print(f"[{args.mode}] {name}: {len(part)} rows, years {yrs.min()}..{yrs.max()}")

    (out / "metadata.json").write_text(json.dumps(meta, indent=2))
    tag = {"temporal": "(train=oldest CVEs, test=newest CVEs)",
           "random": "(matched random control: same sizes, shuffled order)",
           "commit_group": "(random over commits: no commit spans two splits)"}[args.mode]
    print(f"[{args.mode}] wrote {out} {tag}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
