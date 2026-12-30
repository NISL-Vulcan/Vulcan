#!/usr/bin/env python3
"""Top-k neighbour audit for the live-RAG study.

Recomputes, with the same TF-IDF retriever the runs used (vulcan.llm_eval.rag.TfidfRetriever,
k=3), the neighbours retrieved for each of the 237 evaluation functions from the full and
the eval-deduplicated training corpora, and records their labels, cosine similarities and
whether each neighbour is an exact (token-normalized) duplicate of the evaluation function.

Usage: python scripts/experiments/rag_retrieval_audit.py --data ~/vulcan/data --out ~/vulcan/runs_llm/rag_retrieval.jsonl
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO / "src"))
from vulcan.llm_eval.eval_dataset import build_eval_set  # noqa: E402
from vulcan.llm_eval.rag import TfidfRetriever  # noqa: E402
from vulcan.framework.utils.leakage_utils import exact_hash  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    ds = Path(a.data).expanduser() / "datasets"
    items = build_eval_set(str(ds / "bigvul" / "test.parquet"), n=300, seed=3407)
    with open(a.out, "w") as f:
        for corpus, path in (("full", ds / "bigvul" / "train.parquet"),
                             ("clean", ds / "bigvul_rag_clean" / "train.parquet")):
            r = TfidfRetriever(str(path))
            for it in items:
                q = r.vec.transform([it.code])
                sims = (r.X @ q.T).toarray().ravel()
                idx = np.argpartition(-sims, a.k)[:a.k]
                idx = idx[np.argsort(-sims[idx])]          # same selection as TfidfRetriever.topk
                h = exact_hash(it.code)
                dup = [exact_hash(r.codes[i]) == h for i in idx]
                f.write(json.dumps({"corpus": corpus, "idx": it.idx, "label": it.label,
                                    "nbr_rows": [int(i) for i in idx],
                                    "nbr_labels": [int(r.labels[i]) for i in idx],
                                    "nbr_sims": [round(float(sims[i]), 4) for i in idx],
                                    "exact_dup": dup, "top1_exact_dup": bool(dup[0])}) + "\n")
            print(f"[audit] {corpus}: {len(items)} items")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
