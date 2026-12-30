#!/usr/bin/env python3
"""Retrieval-contamination measurement (materializes output/b4_rag_overlap_n237.json).

Question: if a retrieval component indexes the training corpus, how many
evaluation functions would it recall as (near-)exact matches — i.e., how much
would RAG let a model see (almost) itself?

Measures, per dataset, on the SAME deterministic eval sets used by the
LLM/agentic study (seed 3407; 237 Big-Vul and 300 Devign functions):
  - exact-hit rate: token-normalized SHA-256 membership against the FULL
    training split (exact measurement, not sampled);
  - near-duplicate rate: max 5-token-shingle Jaccard >= threshold against a
    SAMPLED subset of the training split (reported as a LOWER BOUND: sampling
    can only miss matches, never invent them).

Run on the data host:
  python scripts/run_b4_overlap.py --out output/b4_rag_overlap_n237.json
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from vulcan.framework.utils.leakage_utils import exact_hash, _shingles  # noqa: E402
from vulcan.llm_eval.eval_dataset import build_eval_set  # noqa: E402

DATA = "data/datasets"
SETS = {
    "bigvul": (f"{DATA}/bigvul/test.parquet", f"{DATA}/bigvul/train.csv"),
    "devign": (f"{DATA}/devign/test.parquet", f"{DATA}/devign/train.csv"),
}


def jaccard_sets(a: set, b: set) -> float:
    if not a and not b:
        return 1.0
    u = len(a | b)
    return (len(a & b) / u) if u else 0.0


def probe(eval_parquet, train_csv, n=300, seed=3407, sample=3000, threshold=0.8):
    import pandas as pd
    items = build_eval_set(eval_parquet, n=n, seed=seed)
    df = pd.read_csv(train_csv)
    fcol = "processed_func" if "processed_func" in df.columns else "func"
    train_codes = df[fcol].astype(str).tolist()

    # exact hits: full-corpus hash membership (exact, not sampled)
    train_hashes = {exact_hash(c) for c in train_codes}
    exact = [exact_hash(it.code) in train_hashes for it in items]

    # near-duplicates: sampled lower bound over the remaining items
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(train_codes), size=min(sample, len(train_codes)),
                     replace=False)
    sample_shingles = [_shingles(train_codes[i]) for i in idx]
    near = []
    for it, ex in zip(items, exact):
        if ex:
            near.append(False)  # exact hits counted separately
            continue
        s = _shingles(it.code)
        near.append(any(jaccard_sets(s, t) >= threshold for t in sample_shingles))

    return {
        "n_items": len(items),
        "seed": seed,
        "exact_hits": int(sum(exact)),
        "exact_rate": round(sum(exact) / len(items), 4),
        "exact_scope": f"full training split ({len(train_codes)} functions)",
        "near_dup_hits_sampled": int(sum(near)),
        "near_dup_rate_lower_bound": round(sum(near) / len(items), 4),
        "near_dup_scope": (f"sampled {len(idx)}/{len(train_codes)} training "
                           f"functions; LOWER BOUND (sampling only misses)"),
        "jaccard_threshold": threshold,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="output/b4_rag_overlap_n237.json")
    ap.add_argument("--n", type=int, default=300,
                    help="eval-set size; 300 reproduces the 237-item LLM study set")
    ap.add_argument("--sample", type=int, default=3000)
    args = ap.parse_args()

    out = {"_claim": ("RAG over the training corpus recalls "
                      "(near-)exact copies of evaluation functions; "
                      "contamination tracks each dataset's leakage rate")}
    for name, (ep, tc) in SETS.items():
        print(f"[b4] probing {name} ...", flush=True)
        out[name] = probe(ep, tc, n=args.n, sample=args.sample)
        print(f"[b4] {name}: exact {out[name]['exact_hits']}/{out[name]['n_items']} "
              f"({out[name]['exact_rate']:.1%}), near-dup >= "
              f"{out[name]['near_dup_hits_sampled']}/{out[name]['n_items']} (sampled)", flush=True)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2))
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
