#!/usr/bin/env python3
"""Training class-ratio (PPNS) sweep driver.

For a base config, sweep PPNS over several imbalance points x several seeds,
train each, collect metrics.json, then aggregate with the stats backbone:
per-PPNS F1 mean + BCa CI, adjacent-point Wilcoxon, and the headline collapse
magnitude (F1 at balanced vs at the most-imbalanced point).

Each run shells out to `python -m vulcan.cli.train --cfg <tmp.yaml>` so it uses
the real training path (deterministic seeds, AMP, the PPNS-aware LineVul loader).

Usage (on the training host, in a CUDA 12.8 environment with the repo on PYTHONPATH):
  python scripts/run_ppns_sweep.py --base configs/bigvul_linevul.yaml \
      --ppns 1.0 0.5 0.2 0.1 0.05 --seeds 3407 1234 2025 --out output/ppns_bigvul

A smaller default grid is used if flags are omitted.
"""
import argparse
import copy
import json
import subprocess
import sys
from pathlib import Path

import yaml


def _run_one(base_cfg: dict, ppns: float, seed: int, save_dir: Path, repo_src: Path,
             overrides: dict | None = None, neg_source: str | None = None) -> dict | None:
    cfg = copy.deepcopy(base_cfg)
    cfg["SEED"] = seed
    cfg["DETERMINISTIC"] = True
    cfg["SAVE_DIR"] = str(save_dir)
    cfg.setdefault("DATASET", {}).setdefault("PARAMS", {}).setdefault("args", {})
    cfg["DATASET"]["PARAMS"]["args"]["ppns"] = ppns
    cfg["DATASET"]["PARAMS"]["args"]["seed"] = seed
    if neg_source is not None:
        cfg["DATASET"]["PARAMS"]["args"]["neg_source"] = neg_source

    # Optional hyperparameter overrides (LR probe / tuning).
    overrides = overrides or {}
    if "lr" in overrides and overrides["lr"] is not None:
        cfg["OPTIMIZER"]["LR"] = overrides["lr"]
    if "epochs" in overrides and overrides["epochs"] is not None:
        cfg["TRAIN"]["EPOCHS"] = overrides["epochs"]
    if "scheduler" in overrides and overrides["scheduler"] is not None:
        cfg["SCHEDULER"]["NAME"] = overrides["scheduler"]
    if "warmup" in overrides and overrides["warmup"] is not None:
        cfg["SCHEDULER"]["WARMUP"] = overrides["warmup"]

    save_dir = save_dir.resolve()
    save_dir.mkdir(parents=True, exist_ok=True)
    # Absolute SAVE_DIR so train.py (run with cwd=repo_src) writes to the right place.
    cfg["SAVE_DIR"] = str(save_dir)
    tmp_cfg = (save_dir / "config.yaml").resolve()
    with open(tmp_cfg, "w") as fp:
        yaml.safe_dump(cfg, fp, sort_keys=False)

    print(f"\n=== run ppns={ppns} seed={seed} -> {save_dir} ===", flush=True)
    proc = subprocess.run(
        [sys.executable, "-m", "vulcan.cli.train", "--cfg", str(tmp_cfg)],
        cwd=str(repo_src),
        env={**__import__("os").environ, "PYTHONPATH": str(repo_src)},
    )
    metrics_file = save_dir / "metrics.json"
    if proc.returncode != 0 or not metrics_file.exists():
        print(f"[sweep] run failed (rc={proc.returncode}) ppns={ppns} seed={seed}")
        return None
    return json.loads(metrics_file.read_text())


def _aggregate(results: list, ppns_points: list, repo_src: Path):
    sys.path.insert(0, str(repo_src))
    from vulcan.framework.stats import bootstrap_ci, wilcoxon_signed_rank  # noqa: E402

    by_ppns = {}
    for r in results:
        by_ppns.setdefault(r["ppns"], []).append(r["f1"])

    print("\n================ PPNS COLLAPSE CURVE ================")
    print(f"{'PPNS':>8} {'n':>3} {'F1 mean':>9} {'95% CI':>22}")
    summary = []
    for p in sorted(by_ppns, reverse=True):
        f1s = by_ppns[p]
        point, lo, hi = bootstrap_ci(f1s, confidence=0.95, n_boot=5000, seed=3407)
        summary.append({"ppns": p, "n": len(f1s), "f1_mean": point, "ci": [lo, hi], "f1s": f1s})
        print(f"{p:>8} {len(f1s):>3} {point:>9.4f}   [{lo:.4f}, {hi:.4f}]")

    # Headline collapse: balanced (max ppns) vs most imbalanced (min ppns).
    if len(summary) >= 2:
        hi_p, lo_p = summary[0], summary[-1]
        drop = hi_p["f1_mean"] - lo_p["f1_mean"]
        rel = drop / hi_p["f1_mean"] * 100 if hi_p["f1_mean"] else 0
        print(f"\nCollapse: F1 {hi_p['f1_mean']:.4f} (ppns={hi_p['ppns']}) "
              f"-> {lo_p['f1_mean']:.4f} (ppns={lo_p['ppns']})  "
              f"= -{drop:.4f} absolute (-{rel:.1f}% relative)")
        if len(hi_p["f1s"]) >= 2 and len(lo_p["f1s"]) == len(hi_p["f1s"]):
            w = wilcoxon_signed_rank(hi_p["f1s"], lo_p["f1s"])
            print(f"Wilcoxon balanced-vs-imbalanced: {w}")
    return summary


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True, nargs="+",
                    help="one or more base config yamls; each is a model×dataset cell")
    ap.add_argument("--ppns", nargs="+", type=float, default=[1.0, 0.5, 0.2, 0.1, 0.05])
    ap.add_argument("--seeds", nargs="+", type=int, default=[3407, 1234, 2025])
    ap.add_argument("--neg-source", nargs="+", default=[None],
                    help="negative-source axis, e.g. all same_commit cross_project")
    ap.add_argument("--out", default="output/ppns_sweep")
    ap.add_argument("--lr", type=float, default=None, help="override OPTIMIZER.LR")
    ap.add_argument("--epochs", type=int, default=None, help="override TRAIN.EPOCHS")
    ap.add_argument("--scheduler", default=None, help="override SCHEDULER.NAME")
    ap.add_argument("--warmup", type=int, default=None, help="override SCHEDULER.WARMUP")
    ap.add_argument("--repo-src", default=None,
                    help="path to repo src/ (PYTHONPATH); defaults to ../src of this script")
    args = ap.parse_args()
    overrides = {"lr": args.lr, "epochs": args.epochs,
                 "scheduler": args.scheduler, "warmup": args.warmup}

    repo_src = Path(args.repo_src) if args.repo_src else (Path(__file__).resolve().parent.parent / "src")
    out_root = Path(args.out)

    # Full grid: config(model×dataset) × neg_source × ppns × seed.
    all_results = []
    for base_path in args.base:
        base_cfg = yaml.safe_load(open(base_path))
        cell = Path(base_path).stem  # e.g. bigvul_codebert
        for neg in args.neg_source:
            for ppns in args.ppns:
                for seed in args.seeds:
                    parts = [cell]
                    if neg is not None:
                        parts.append(f"neg{neg}")
                    parts.append(f"ppns{ppns}_seed{seed}".replace(".", "p"))
                    tag = "__".join(parts)
                    r = _run_one(base_cfg, ppns, seed, out_root / tag, repo_src,
                                 overrides, neg_source=neg)
                    if r is not None:
                        r["cell"] = cell
                        r["config"] = base_path
                        all_results.append(r)
                        (out_root / "all_results.jsonl").open("a").write(json.dumps(r) + "\n")

    if not all_results:
        print("[sweep] no successful runs; aborting aggregation.")
        return 1

    # Aggregate one collapse curve per (cell, neg_source).
    summaries = {}
    groups = {}
    for r in all_results:
        key = r["cell"] + ("" if r.get("neg_source") in (None, "all") else f"/{r['neg_source']}")
        groups.setdefault(key, []).append(r)
    for key, rs in groups.items():
        print(f"\n##### {key} #####")
        summaries[key] = _aggregate(rs, args.ppns, repo_src)

    (out_root / "collapse_summary.json").write_text(json.dumps(summaries, indent=2))
    print(f"\n[sweep] {len(all_results)} runs across {len(summaries)} curve(s). "
          f"Summary -> {out_root / 'collapse_summary.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
