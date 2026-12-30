#!/usr/bin/env python3
"""Additional splits for the experiments. Run prepare_data.py first.

Outputs under <data>/datasets/:
  bigvul_commitgroup/                Big-Vul pooled and split at random over fix commits: no
                                     commit spans two splits; sizes as bigvul_random (+/- one commit)
  primevul_random/                   PrimeVul pooled, function-level random split with the official
                                     train/val sizes: the size-matched control for its time split
  bigvul_lqcv/fold{k}/{train,heldout}.parquet
                                     5-fold split of bigvul_lq/train (stratified by label, grouped by
                                     commit so sibling functions never straddle folds); heldout rows
                                     carry __lq_row__ = row in bigvul_lq/train.parquet
  --build-cl                         out-of-fold scores -> bigvul_lq/train_cl.parquet with
                                     column lq_cl (top-k positives by score, k = #lq_verified
                                     positives; negatives unchanged; other positives NaN)

Usage:
  python scripts/experiments/prepare_extra_splits.py --data ~/vulcan/data
  python scripts/experiments/prepare_extra_splits.py --data ~/vulcan/data --build-cl --runs ~/vulcan/runs
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 3407


def run(cmd):
    print("[prep] $", " ".join(map(str, cmd)), flush=True)
    subprocess.run([str(c) for c in cmd], check=True)


def check_commit_integrity(d: Path, col: str = "commit_id") -> dict:
    parts = {s: pd.read_parquet(d / f"{s}.parquet", columns=[col, "target"]) for s in ("train", "val", "test")}
    sets = {s: set(p[col].astype(str)) for s, p in parts.items()}
    cross = len(sets["train"] & sets["test"]) + len(sets["train"] & sets["val"]) + len(sets["val"] & sets["test"])
    rep = {"sizes": {s: len(p) for s, p in parts.items()}, "pos": {s: int(p.target.sum()) for s, p in parts.items()},
           "commits_spanning_splits": cross}
    print(f"[prep] {d.name}: {rep}")
    if cross:
        raise ValueError(f"{d}: {cross} commits span two splits")
    return rep


def prep_lqcv(ds: Path, k: int = 5) -> dict:
    from sklearn.model_selection import StratifiedGroupKFold
    tr = pd.read_parquet(ds / "bigvul_lq" / "train.parquet")
    tr["__lq_row__"] = np.arange(len(tr))
    cv = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=SEED)
    rep = {}
    for f, (a, b) in enumerate(cv.split(tr, tr["target"], groups=tr["commit_id"].astype(str))):
        d = ds / "bigvul_lqcv" / f"fold{f}"
        d.mkdir(parents=True, exist_ok=True)
        tr.iloc[a].reset_index(drop=True).to_parquet(d / "train.parquet", index=False)
        tr.iloc[b].reset_index(drop=True).to_parquet(d / "heldout.parquet", index=False)
        rep[f"fold{f}"] = {"train": int(len(a)), "heldout": int(len(b)),
                           "heldout_pos": int(tr.iloc[b]["target"].sum())}
    (ds / "bigvul_lqcv" / "metadata.json").write_text(json.dumps(rep, indent=2))
    print(f"[prep] bigvul_lqcv: {rep}")
    return rep


def build_cl(ds: Path, runs: Path, k: int = 5) -> dict:
    tr = pd.read_parquet(ds / "bigvul_lq" / "train.parquet")
    score = np.full(len(tr), np.nan)
    for f in range(k):
        held = pd.read_parquet(ds / "bigvul_lqcv" / f"fold{f}" / "heldout.parquet", columns=["__lq_row__", "target"])
        pred = runs / "lqcv" / f"bigvul_lqcv_fold{f}" / "linevul" / "native_seed3407" / f"predictions_fold{f}_heldout.jsonl"
        recs = [json.loads(l) for l in open(pred)]
        if len(recs) != len(held):
            raise ValueError(f"{pred}: {len(recs)} predictions for {len(held)} held-out rows")
        for r in recs:
            row = int(r["row"])
            if int(r["label"]) != int(held["target"].iat[row]):
                raise ValueError(f"{pred}: label mismatch at row {row}")
            score[int(held["__lq_row__"].iat[row])] = float(r["score"])
    if np.isnan(score).any():
        raise ValueError(f"{int(np.isnan(score).sum())} training rows without an out-of-fold score")
    pos = tr["target"].to_numpy() == 1
    n_keep = int((tr["lq_verified"] == 1).sum())
    pos_idx = np.flatnonzero(pos)
    keep = pos_idx[np.argsort(-score[pos_idx], kind="stable")[:n_keep]]
    col = np.where(pos, np.nan, 0.0)
    col[keep] = 1.0
    out = tr.copy()
    out["lq_cl"] = col
    out["oof_score"] = score
    out.to_parquet(ds / "bigvul_lq" / "train_cl.parquet", index=False)
    ver = set(np.flatnonzero((tr["lq_verified"] == 1).to_numpy()).tolist())
    sel = set(keep.tolist())
    rep = {"positives": int(pos.sum()), "kept": n_keep, "overlap_with_verified": len(ver & sel),
           "jaccard_with_verified": round(len(ver & sel) / max(len(ver | sel), 1), 4),
           "score_threshold": float(score[keep].min()),
           "oof_score_mean": {"verified_pos": float(np.mean(score[list(ver)])),
                              "unverified_pos": float(np.mean(score[sorted(set(pos_idx.tolist()) - ver)])),
                              "neg": float(np.mean(score[~pos]))}}
    (ds / "bigvul_lq" / "cl_metadata.json").write_text(json.dumps(rep, indent=2))
    print(f"[prep] confident-learning arm: {rep}")
    return rep


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--skip", nargs="*", default=[])
    ap.add_argument("--build-cl", action="store_true")
    ap.add_argument("--runs", default=None)
    a = ap.parse_args()
    ds = Path(a.data).expanduser().resolve() / "datasets"
    if a.build_cl:
        build_cl(ds, Path(a.runs).expanduser().resolve())
        return 0
    py, scripts = sys.executable, Path(__file__).resolve().parent.parent
    if "commitgroup" not in a.skip:
        run([py, scripts / "prepare_temporal_split.py", "--data", ds / "bigvul", "--out", ds / "bigvul_commitgroup",
             "--mode", "commit_group", "--seed", SEED])
        check_commit_integrity(ds / "bigvul_commitgroup")
    if "pvrandom" not in a.skip:
        run([py, scripts / "prepare_temporal_split.py", "--data", ds / "primevul", "--out", ds / "primevul_random",
             "--mode", "random", "--seed", SEED, "--match-source-sizes"])
    if "lqcv" not in a.skip:
        prep_lqcv(ds)
    print("[prep] done")
    return 0


if __name__ == "__main__":
    sys.exit(main())
