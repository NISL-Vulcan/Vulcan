#!/usr/bin/env python3
"""Bag-of-tokens baseline (Risse et al. ISSTA'25: benchmarks can be "solved"
from surface statistics). TF-IDF over code tokens + class-weighted logistic regression,
trained under the SAME training-ratio subsamples (ppns, seed) as the deep models
(vulcan.framework.sampling.apply_ppns), scored on the same test splits.

Usage: python scripts/experiments/bow_baseline.py --data ~/vulcan/data --out ~/vulcan/runs_bow -j 24
"""
import argparse
import json
import sys
from itertools import product
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO / "src"))

DATASETS = {"primevul": "func", "bigvul": "processed_func", "devign": "func"}
RATIOS = [None, 1.0, 0.5, 0.2, 0.1, 0.05]
SEEDS = [3407, 1234, 2025, 42, 777]
TOKEN = r"[A-Za-z_][A-Za-z0-9_]*|\d+|==|!=|<=|>=|->|\+\+|--|&&|\|\||<<|>>|[^\sA-Za-z0-9_]"


def run(item):
    ds, ppns, seed, data, out = item
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import f1_score, roc_auc_score
    from vulcan.framework.sampling import apply_ppns
    tag = f"{ds}/{'native' if ppns is None else f'ppns{ppns}'.replace('.', 'p')}_seed{seed}"
    dst = Path(out) / tag
    if (dst / "metrics.json").exists():
        return f"skip {tag}"
    col = DATASETS[ds]
    tr = pd.read_parquet(Path(data) / "datasets" / ds / "train.parquet", columns=[col, "target"])
    te = pd.read_parquet(Path(data) / "datasets" / ds / "test.parquet", columns=[col, "target"])
    if ppns is not None:
        res = apply_ppns(tr["target"].astype(int).tolist(), ppns=float(ppns), mode="downsample", seed=seed)
        tr = tr.iloc[res.keep_idx].reset_index(drop=True)
    vec = TfidfVectorizer(token_pattern=TOKEN, lowercase=False, max_features=50000,
                          ngram_range=(1, 1), sublinear_tf=True, dtype=np.float32)
    Xtr = vec.fit_transform(tr[col].astype(str))
    Xte = vec.transform(te[col].astype(str))
    clf = LogisticRegression(max_iter=2000, class_weight="balanced", random_state=seed, C=1.0)
    clf.fit(Xtr, tr["target"].astype(int))
    pred = clf.predict(Xte)
    score = clf.predict_proba(Xte)[:, 1]
    y = te["target"].astype(int)
    m = {"dataset": ds, "ppns": ppns, "seed": seed, "n_train": int(len(tr)),
         "train_pos": int(tr["target"].sum()),
         "test_f1": float(f1_score(y, pred, average="macro")),
         "test_f1_pos": float(f1_score(y, pred, average="binary", zero_division=0)),
         "test_roc_auc": float(roc_auc_score(y, score))}
    dst.mkdir(parents=True, exist_ok=True)
    (dst / "metrics.json").write_text(json.dumps(m, indent=2))
    return f"done {tag} macroF1={m['test_f1']:.3f} f1pos={m['test_f1_pos']:.3f}"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("-j", type=int, default=16)
    a = ap.parse_args()
    data, out = str(Path(a.data).expanduser().resolve()), str(Path(a.out).expanduser().resolve())
    items = [(d, p, s, data, out) for d, p, s in product(DATASETS, RATIOS, SEEDS)]
    with Pool(a.j) as pool:
        for msg in pool.imap_unordered(run, items):
            print("[bow]", msg, flush=True)
    rows = [json.loads(p.read_text()) for p in Path(out).rglob("metrics.json")]
    df = pd.DataFrame(rows)
    df["ratio"] = df["ppns"].map(lambda v: "native" if v is None or v != v else str(v))
    summ = df.groupby(["dataset", "ratio"]).agg(n=("seed", "count"), test_f1=("test_f1", "mean"),
                                                 test_f1_sd=("test_f1", "std"),
                                                 test_f1_pos=("test_f1_pos", "mean"),
                                                 roc_auc=("test_roc_auc", "mean")).reset_index()
    summ.to_csv(Path(out) / "bow_summary.csv", index=False)
    print(summ.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
