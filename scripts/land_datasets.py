#!/usr/bin/env python3
"""Land function-level Big-Vul and Devign into Parquet for Vulcan.

The on-disk legacy data (MSR_20 / devign csv) is commit-level raw material, not
function-level training data. This script pulls the PUBLIC function-level
releases and writes them to Parquet with the columns the existing Vulcan
loaders expect:

  - Big-Vul  -> processed_func, target, (+ CVE/CWE/commit/publish_date kept for
               the temporal and negative-source conditions)
  - Devign   -> func, target, project  (27,318 functions: FFmpeg + QEMU)

Output layout (under --out, default ./data/datasets):
  data/datasets/bigvul/{train,val,test}.parquet + metadata.json
  data/datasets/devign/{train,val,test}.parquet + metadata.json

Designed to run on a host with network access. Idempotent: re-running overwrites.
Deterministic splits (seed 3407) so every consumer sees the same partition.

Sources are tried in order with fallback; if all fail for a dataset it is
skipped with a clear message rather than crashing the whole run.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 3407


# ----------------------------- helpers ------------------------------------- #
def _split_df(df: pd.DataFrame, seed: int = SEED):
    """Deterministic stratified 80/10/10 train/val/test on the 'target' column."""
    from sklearn.model_selection import train_test_split

    strat = df["target"] if df["target"].nunique() > 1 else None
    train, rest = train_test_split(df, test_size=0.2, random_state=seed, stratify=strat)
    strat_rest = rest["target"] if rest["target"].nunique() > 1 else None
    val, test = train_test_split(rest, test_size=0.5, random_state=seed, stratify=strat_rest)
    return train, val, test


def _write(df: pd.DataFrame, out_dir: Path, name: str, extra_meta: dict,
           also_csv: bool = True):
    out_dir.mkdir(parents=True, exist_ok=True)
    train, val, test = _split_df(df)
    for split, part in (("train", train), ("val", val), ("test", test)):
        part = part.reset_index(drop=True)
        part.to_parquet(out_dir / f"{split}.parquet", index=False)
        # CSV mirror so the existing LineVul/devign loaders (which call
        # pd.read_csv and expect processed_func/target or func/target) work
        # with zero loader changes; new PPNS code reads the Parquet.
        if also_csv:
            part.to_csv(out_dir / f"{split}.csv", index=False)

    pos = int((df["target"] == 1).sum())
    neg = int((df["target"] == 0).sum())
    meta = {
        "dataset": name,
        "n_total": int(len(df)),
        "n_vulnerable": pos,
        "n_benign": neg,
        "pos_ratio": round(pos / max(len(df), 1), 4),
        "splits": {"train": len(train), "val": len(val), "test": len(test)},
        "columns": list(df.columns),
        "seed": SEED,
        **extra_meta,
    }
    (out_dir / "metadata.json").write_text(json.dumps(meta, indent=2))
    print(f"[{name}] wrote {len(df)} rows "
          f"(vuln={pos}, benign={neg}, pos_ratio={meta['pos_ratio']}) -> {out_dir}")
    return meta


# ----------------------------- Big-Vul ------------------------------------- #
def land_bigvul(out: Path) -> bool:
    """Function-level Big-Vul via HuggingFace datasets, with column normalization."""
    try:
        from datasets import load_dataset
    except ImportError:
        print("[bigvul] `datasets` not installed; cannot fetch. `pip install datasets`.")
        return False

    # bstee615/bigvul: parquet, function-level, cols include func_before/func_after,
    # vul, CVE ID, CWE ID, commit_id, project, lang. Load all splits and merge so
    # we re-split deterministically ourselves.
    candidates = ["bstee615/bigvul", "benjis/bigvul"]
    df = None
    for repo in candidates:
        try:
            print(f"[bigvul] trying HF dataset {repo} ...")
            parts = []
            for sp in ("train", "validation", "test"):
                try:
                    parts.append(load_dataset(repo, split=sp).to_pandas())
                except Exception:
                    pass
            if not parts:
                parts = [load_dataset(repo, split="train").to_pandas()]
            df = pd.concat(parts, ignore_index=True)
            print(f"[bigvul] loaded {len(df)} rows from {repo}; cols={list(df.columns)[:12]}")
            break
        except Exception as exc:  # noqa: BLE001
            print(f"[bigvul] {repo} failed: {exc}")
    if df is None:
        print("[bigvul] all sources failed; skipping.")
        return False

    # The vulnerable function is func_before; normalize to processed_func / target.
    func_col = next((c for c in ("processed_func", "func_before", "func", "code")
                     if c in df.columns), None)
    label_col = next((c for c in ("target", "vul", "label", "vulnerable")
                      if c in df.columns), None)
    if func_col is None or label_col is None:
        print(f"[bigvul] could not find func/label columns in {list(df.columns)}; skipping.")
        return False

    keep = {func_col: "processed_func", label_col: "target"}
    for meta_col in ("CVE ID", "cve_id", "CWE ID", "cwe_id", "commit_id", "commit_hash",
                     "publish_date", "project", "version_before_fix", "version_after_fix"):
        if meta_col in df.columns:
            keep[meta_col] = meta_col
    out_df = df[list(keep)].rename(columns=keep).copy()
    out_df["target"] = out_df["target"].astype(int)
    out_df = out_df.dropna(subset=["processed_func"]).reset_index(drop=True)

    _write(out_df, out / "bigvul", "bigvul",
           {"source": "huggingface", "note": "function-level; metadata cols kept for the temporal and negative-source conditions"})
    return True


# ----------------------------- Devign -------------------------------------- #
def land_devign(out: Path, function_json: str | None) -> bool:
    """Devign function-level (27,318 funcs). Prefers a local function.json path."""
    df = None
    if function_json and Path(function_json).exists():
        print(f"[devign] reading local {function_json}")
        df = pd.read_json(function_json)
    else:
        # DetectVul/devign: parquet, cols func/target/project/commit_id.
        # (code_x_glue_cc_defect_detection is a removed loading-script dataset,
        # unusable under datasets>=3; this parquet repo replaces it.)
        for repo in ("DetectVul/devign",):
            try:
                from datasets import load_dataset
                print(f"[devign] trying HF dataset {repo} ...")
                parts = []
                for sp in ("train", "validation", "test"):
                    try:
                        parts.append(load_dataset(repo, split=sp).to_pandas())
                    except Exception:
                        pass
                if not parts:
                    parts = [load_dataset(repo, split="train").to_pandas()]
                df = pd.concat(parts, ignore_index=True)
                print(f"[devign] loaded {len(df)} rows from {repo}; cols={list(df.columns)[:8]}")
                break
            except Exception as exc:  # noqa: BLE001
                print(f"[devign] {repo} fetch failed: {exc}")

    if df is None:
        print("[devign] no source available; pass --devign-json /path/to/function.json")
        return False

    func_col = next((c for c in ("func", "code", "function") if c in df.columns), None)
    label_col = next((c for c in ("target", "label", "vulnerability", "vul")
                      if c in df.columns), None)
    if func_col is None or label_col is None:
        print(f"[devign] missing func/label cols in {list(df.columns)}; skipping.")
        return False

    keep = {func_col: "func", label_col: "target"}
    # commit_id is kept for commit-level aggregation. Adding a
    # column does not change the split: _split_df stratifies on target over the
    # same row order, so train/val/test membership is identical to earlier runs.
    for meta_col in ("project", "commit_id"):
        if meta_col in df.columns:
            keep[meta_col] = meta_col
    out_df = df[list(keep)].rename(columns=keep).copy()
    out_df["target"] = out_df["target"].astype(int)
    out_df = out_df.dropna(subset=["func"]).reset_index(drop=True)

    _write(out_df, out / "devign", "devign",
           {"source": function_json or "huggingface:code_x_glue_cc_defect_detection",
            "note": "FFmpeg+QEMU function level"})
    return True


def main() -> int:
    ap = argparse.ArgumentParser(description="Land function-level Big-Vul + Devign to Parquet.")
    ap.add_argument("--out", default="./data/datasets", help="output root")
    ap.add_argument("--devign-json", default=None, help="optional local Devign function.json")
    ap.add_argument("--only", choices=["bigvul", "devign"], default=None,
                    help="land only one dataset")
    args = ap.parse_args()
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)

    ok = {}
    if args.only in (None, "bigvul"):
        ok["bigvul"] = land_bigvul(out)
    if args.only in (None, "devign"):
        ok["devign"] = land_devign(out, args.devign_json)

    print("\n=== landing summary ===")
    for k, v in ok.items():
        print(f"  {k:8s}: {'OK' if v else 'FAILED/SKIPPED'}")
    # Exit non-zero only if everything we attempted failed.
    return 0 if any(ok.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
