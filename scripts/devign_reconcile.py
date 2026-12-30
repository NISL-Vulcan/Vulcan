#!/usr/bin/env python3
"""Devign reproduction-boundary reconciliation.

Only part of the original Devign data is public. This script gives a verifiable
count: how many functions, per project, are
actually in the landed Devign data, vs what the original Devign paper used.

It produces a provenance table distinguishing:
  - functions we HAVE / can load (FFmpeg + QEMU, the public subset)
  - projects the original paper used but NEVER released (Linux, Wireshark) —
    which we DO NOT fabricate counts for.

Optionally, given per-seed reproduced F1 scores and the published Devign F1, it
runs a TOST equivalence test (pre-registered margin) so "faithful reproduction"
is backed by statistics rather than a naked number.

Usage:
  python scripts/devign_reconcile.py --data data/datasets/devign
  python scripts/devign_reconcile.py --data ... --reproduced 0.62 0.63 0.61 --published 0.64 --delta 0.03
"""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd

# Projects the original Devign paper used. FFmpeg+QEMU were released; the other
# two were not. We never invent counts for the unreleased ones.
ORIGINAL_PROJECTS = ["FFmpeg", "QEMU", "Linux", "Wireshark"]
RELEASED = {"ffmpeg", "qemu"}


def reconcile(data_dir: Path) -> dict:
    frames = []
    for split in ("train", "val", "test"):
        p = data_dir / f"{split}.parquet"
        if p.exists():
            df = pd.read_parquet(p)
            df["__split"] = split
            frames.append(df)
    if not frames:
        raise FileNotFoundError(f"no parquet splits under {data_dir}")
    df = pd.concat(frames, ignore_index=True)

    total = len(df)
    pos = int((df["target"] == 1).sum())
    neg = int((df["target"] == 0).sum())

    per_project = {}
    if "project" in df.columns:
        for proj, sub in df.groupby("project"):
            per_project[str(proj)] = {
                "functions": int(len(sub)),
                "vulnerable": int((sub["target"] == 1).sum()),
                "benign": int((sub["target"] == 0).sum()),
            }

    # provenance table for the 4 original projects
    provenance = []
    for proj in ORIGINAL_PROJECTS:
        key = proj.lower()
        loaded = per_project.get(proj) or per_project.get(key) or None
        provenance.append({
            "project": proj,
            "released_by_original": key in RELEASED,
            "loaded_here": loaded is not None,
            "loaded_functions": (loaded["functions"] if loaded else None),
            "note": ("counted from landed data" if loaded
                     else ("never publicly released — not reconstructed" if key not in RELEASED
                           else "released but absent from this landing")),
        })

    return {
        "total_loaded_functions": total,
        "vulnerable": pos,
        "benign": neg,
        "per_project": per_project,
        "provenance_vs_original": provenance,
        "honest_statement": (
            f"We load {total} function-level samples (FFmpeg+QEMU public subset). "
            "The original 4-project release (incl. Linux, Wireshark) was never fully "
            "published; we quantify only the public subset and do NOT reconstruct "
            "counts for the unreleased projects."
        ),
    }


def tost_equivalence(reproduced, published, delta, repo_src: Path):
    sys.path.insert(0, str(repo_src))
    from vulcan.framework.stats import tost_one_sample, bootstrap_ci
    point, lo, hi = bootstrap_ci(reproduced, confidence=0.95, n_boot=5000, seed=3407)
    res = tost_one_sample(reproduced, delta=delta, reference=published)
    return {
        "reproduced_mean": point,
        "reproduced_95ci": [lo, hi],
        "published": published,
        "delta_margin": delta,
        "tost": str(res),
        "equivalent": res.equivalent,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="landed devign dir with {train,val,test}.parquet")
    ap.add_argument("--out", default=None, help="write JSON report here")
    ap.add_argument("--reproduced", nargs="+", type=float, default=None,
                    help="per-seed reproduced F1 scores for TOST")
    ap.add_argument("--published", type=float, default=None, help="published Devign F1")
    ap.add_argument("--delta", type=float, default=None, help="pre-registered equivalence margin")
    ap.add_argument("--repo-src", default=None)
    args = ap.parse_args()

    report = reconcile(Path(args.data))
    print(json.dumps(report, indent=2, ensure_ascii=False))

    if args.reproduced and args.published is not None and args.delta is not None:
        repo_src = Path(args.repo_src) if args.repo_src else (Path(__file__).resolve().parent.parent / "src")
        report["equivalence"] = tost_equivalence(args.reproduced, args.published, args.delta, repo_src)
        print("\n=== TOST equivalence ===")
        print(report["equivalence"]["tost"])

    if args.out:
        Path(args.out).write_text(json.dumps(report, indent=2, ensure_ascii=False))
        print(f"\n[reconcile] wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
