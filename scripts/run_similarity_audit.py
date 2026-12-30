#!/usr/bin/env python3
"""Dataset separability audit (vulnerable vs benign).

Replaces the legacy KL-on-2D-t-SNE separability claim with genuine
high-dimensional distribution-separation metrics. For one landed dataset split
this driver:

  1. loads the split (Parquet preferred, CSV fallback),
  2. embeds the code column via similarity.embed_code (TF-IDF -> PCA),
  3. calls similarity.dataset_separability(X, labels) to compute
       - MMD^2 with a permutation-test p-value (the primary + significance test),
       - sliced Wasserstein-1,
       - mean per-dimension JSD,
     for the vulnerable(1) vs benign(0) sub-populations.

The MMD permutation p-value answers "are the two classes separable at all"; a
large p (n.s.) is itself a finding — it means the embedding cannot tell vulnerable
from benign, motivating the rest of the study.

Rows are capped (--sample) before the O(n^2) MMD kernel and sampled reproducibly
(seed 3407) so the audit is tractable on Big-Vul-scale corpora.

Usage:
  python scripts/run_similarity_audit.py \
      --data data/datasets/bigvul \
      --split train --sample 4000 --out output/sep_bigvul.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd


def _load_split(data_dir: Path, split: str) -> pd.DataFrame:
    """Load one split, preferring Parquet then CSV; empty frame if absent."""
    for ext in ("parquet", "csv"):
        p = data_dir / f"{split}.{ext}"
        if p.exists():
            try:
                return pd.read_parquet(p) if ext == "parquet" else pd.read_csv(p)
            except Exception as exc:  # corrupt / unreadable file
                print(f"[sep] failed to read {p}: {exc}")
                return pd.DataFrame()
    return pd.DataFrame()


def _func_col(df: pd.DataFrame) -> Optional[str]:
    """Auto-detect the code column: processed_func (bigvul) else func (devign)."""
    for c in ("processed_func", "func"):
        if c in df.columns:
            return c
    return None


def _sample(df: pd.DataFrame, cap: int, seed: int) -> pd.DataFrame:
    """Reproducibly downsample to at most ``cap`` rows (keeps both classes)."""
    if cap <= 0 or len(df) <= cap:
        return df
    return df.sample(n=cap, random_state=seed).reset_index(drop=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True,
                    help="dataset dir holding {train,val,test}.{parquet,csv}")
    ap.add_argument("--split", default="train", help="split to audit (default train)")
    ap.add_argument("--also-test", action="store_true",
                    help="additionally audit the test split in the same run")
    ap.add_argument("--sample", type=int, default=4000,
                    help="row cap before the O(n^2) MMD (sampled reproducibly)")
    ap.add_argument("--dim", type=int, default=256, help="TF-IDF vocab size")
    ap.add_argument("--pca-dim", type=int, default=64, help="PCA target dim")
    ap.add_argument("--n-perm", type=int, default=1000, help="MMD permutations")
    ap.add_argument("--seed", type=int, default=3407)
    ap.add_argument("--out", default=None, help="path to dump JSON report")
    ap.add_argument("--repo-src", default=None, help="override src/ on sys.path")
    args = ap.parse_args()

    repo_src = Path(args.repo_src) if args.repo_src else (
        Path(__file__).resolve().parent.parent / "src")
    sys.path.insert(0, str(repo_src))
    try:
        from vulcan.framework.similarity import embed_code, dataset_separability
    except Exception as exc:
        print(f"[sep] cannot import vulcan.framework.similarity from {repo_src}: {exc}")
        return 1

    data = Path(args.data)
    if not data.exists():
        print(f"[sep] data dir not found: {data}")
        return 1

    splits = [args.split] + (["test"] if args.also_test and args.split != "test" else [])
    report = {"dataset": data.name, "sample_cap": args.sample,
              "seed": args.seed, "splits": {}}
    any_ok = False

    for split in splits:
        df = _load_split(data, split)
        if df.empty:
            print(f"[sep] {split}: missing or empty under {data} — skipped")
            report["splits"][split] = {"error": "missing or empty split"}
            continue
        fc = _func_col(df)
        if fc is None:
            print(f"[sep] {split}: no func column (processed_func/func) — skipped")
            report["splits"][split] = {"error": "no func column"}
            continue
        if "target" not in df.columns:
            print(f"[sep] {split}: no 'target' label column — skipped")
            report["splits"][split] = {"error": "no target column"}
            continue

        df = df.dropna(subset=[fc, "target"])
        df = _sample(df, args.sample, args.seed)
        codes = df[fc].astype(str).tolist()
        labels = df["target"].astype(int).to_numpy()
        n = len(codes)
        n_vul = int((labels == 1).sum())
        n_benign = int((labels == 0).sum())
        print(f"\n[sep] {split}: n={n} (vul={n_vul}, benign={n_benign}), "
              f"func_col='{fc}'")

        if n_vul < 2 or n_benign < 2:
            print(f"[sep] {split}: need >=2 per class — skipped")
            report["splits"][split] = {"n": n, "n_vul": n_vul, "n_benign": n_benign,
                                       "error": "need >=2 samples per class"}
            continue

        try:
            X = embed_code(codes, dim=args.dim, pca_dim=args.pca_dim, seed=args.seed)
            sep = dataset_separability(X, labels, seed=args.seed, n_perm=args.n_perm)
        except Exception as exc:
            print(f"[sep] {split}: separability computation failed: {exc}")
            report["splits"][split] = {"n": n, "error": f"compute failed: {exc}"}
            continue

        sep = {k: (float(v) if isinstance(v, (np.floating, float)) else v)
               for k, v in sep.items()}
        report["splits"][split] = {"n": n, "embed_dim": int(X.shape[1]),
                                   "separability": sep}
        any_ok = True

        if "error" in sep:
            print(f"[sep] {split}: {sep['error']}")
            continue
        verdict = "SEPARABLE" if sep["mmd_p"] < 0.05 else "n.s. (indistinguishable)"
        print(f"  MMD^2       = {sep['mmd2']:.5f}  "
              f"(p={sep['mmd_p']:.4g}, sigma={sep['mmd_sigma']:.3f}) -> {verdict}")
        print(f"  Wasserstein = {sep['wasserstein']:.5f}")
        print(f"  JSD         = {sep['jsd']:.5f}")
        print(f"  n_vul={sep['n_vul']}, n_benign={sep['n_benign']}")

    print("\n=== separability audit summary ===")
    print(json.dumps(report, indent=2))
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2))
        print(f"[sep] wrote {out}")

    return 0 if any_ok else 1


if __name__ == "__main__":
    sys.exit(main())
