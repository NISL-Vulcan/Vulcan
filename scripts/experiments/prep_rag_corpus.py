#!/usr/bin/env python3
"""Retrieval corpora for the live-RAG study.

full  : the Big-Vul training split as is (contains exact duplicates of evaluation functions)
clean : the same split minus every function whose token-normalized hash equals that of any
        function in the 237-function evaluation set (leakage_utils.exact_hash)
Also writes, per evaluation item, whether it is leaked (has an exact duplicate in train).

Usage: python scripts/experiments/prep_rag_corpus.py --data ~/vulcan/data
"""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO / "src"))
from vulcan.framework.utils.leakage_utils import exact_hash  # noqa: E402
from vulcan.llm_eval.eval_dataset import build_eval_set  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    a = ap.parse_args()
    ds = Path(a.data).expanduser() / "datasets"
    train = pd.read_parquet(ds / "bigvul" / "train.parquet")
    items = build_eval_set(str(ds / "bigvul" / "test.parquet"), n=300, seed=3407)
    eval_h = {exact_hash(it.code): it.idx for it in items}
    th = train["processed_func"].astype(str).map(exact_hash)
    leaked_idx = sorted({eval_h[h] for h in set(th) & set(eval_h)})
    clean = train[~th.isin(set(eval_h))].reset_index(drop=True)
    out = ds / "bigvul_rag_clean"
    out.mkdir(parents=True, exist_ok=True)
    clean.to_parquet(out / "train.parquet", index=False)
    meta = {"train_rows": int(len(train)), "clean_rows": int(len(clean)),
            "removed": int(len(train) - len(clean)), "eval_items": len(items),
            "eval_items_leaked": len(leaked_idx), "leaked_idx": leaked_idx}
    (out / "metadata.json").write_text(json.dumps(meta, indent=2))
    print({k: v for k, v in meta.items() if k != "leaked_idx"})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
