#!/usr/bin/env python3
"""Performance ablation driver: per-technique throughput measurement.

This driver toggles the four
optimization techniques INDEPENDENTLY (AMP / torch.compile / gradient-
checkpointing / async-dataloader), trains a short run for each config, reads the
true train_ips that train.py now records, and reports per-config IPS mean ± 95%
CI over N seeds.

It runs two reference points explicitly to avoid the unfair-baseline trap:
  - "clean"   : everything OFF (num_workers=0, no amp/compile/checkpoint)
  - "all"     : everything ON
plus each single technique toggled on from clean, so each technique's marginal
speedup is attributable.

Usage:
  python scripts/run_ablation_sweep.py --base configs/bigvul_linevul.yaml \
      --seeds 3407 1234 2025 --epochs 1 --out output/ablation_bigvul
"""
import argparse
import copy
import json
import os
import subprocess
import sys
from pathlib import Path

import yaml

# Each ablation cell: a name + the TRAIN overrides it sets.
# Single-technique cells isolate each effect from the clean baseline; the
# combination cells measure honest stacking. No pre-set target -- report the
# best combination that actually emerges.
_OFF = {"AMP": False, "USE_COMPILE": False, "USE_TF32": False,
        "USE_GRAD_CHECKPOINT": False, "NUM_WORKERS": 0,
        "PIN_MEMORY": False, "PERSISTENT_WORKERS": False, "FUSED_OPTIMIZER": False,
        "AMP_DTYPE": "fp16"}


def _cell(attn=None, **on):
    """A cell = TRAIN overrides + an optional model attn_implementation.

    attn is applied to MODEL.PARAMS.args (not TRAIN), so SDPA/flash can be
    ablated like the other toggles.
    """
    c = dict(_OFF)
    c.update(on)
    if attn is not None:
        c["__attn__"] = attn
    return c


CELLS = {
    # baseline + original single techniques
    "clean":            _cell(),
    "amp":              _cell(AMP=True),
    "async":            _cell(NUM_WORKERS=8),
    "compile":          _cell(USE_COMPILE=True),
    "grad_ckpt":        _cell(USE_GRAD_CHECKPOINT=True),
    "tf32":             _cell(USE_TF32=True),
    # --- extended single techniques (A: data pipeline, B: compute/optimizer) ---
    "pin_persist":      _cell(NUM_WORKERS=8, PIN_MEMORY=True, PERSISTENT_WORKERS=True),
    "fused":            _cell(FUSED_OPTIMIZER=True),
    "bf16":             _cell(AMP=True, AMP_DTYPE="bf16"),
    "sdpa":             _cell(attn="sdpa"),
    # --- stacking on the AMP ceiling (the effective accelerators only) ---
    "amp_tf32":         _cell(AMP=True, USE_TF32=True),
    "amp_fused":        _cell(AMP=True, FUSED_OPTIMIZER=True),
    "amp_sdpa":         _cell(AMP=True, attn="sdpa"),
    "amp_pin_persist":  _cell(AMP=True, NUM_WORKERS=8, PIN_MEMORY=True, PERSISTENT_WORKERS=True),
    "amp_fused_sdpa":   _cell(AMP=True, FUSED_OPTIMIZER=True, attn="sdpa"),
    # best-effort stack of everything that helps (data + compute + optimizer)
    "amp_fused_sdpa_pin":
                        _cell(AMP=True, FUSED_OPTIMIZER=True, attn="sdpa",
                              NUM_WORKERS=8, PIN_MEMORY=True, PERSISTENT_WORKERS=True),
    # original bundled "all" (incl. the counter-productive checkpoint)
    "all":              _cell(AMP=True, USE_COMPILE=True, USE_TF32=True,
                              USE_GRAD_CHECKPOINT=True, NUM_WORKERS=8),
}


def _run(base_cfg, cell_name, overrides, seed, save_dir, repo_src):
    cfg = copy.deepcopy(base_cfg)
    cfg["SEED"] = seed
    cfg["DETERMINISTIC"] = False  # speed measurement keeps the autotuner on
    cfg["SAVE_DIR"] = str(save_dir.resolve())
    overrides = dict(overrides)
    attn = overrides.pop("__attn__", None)
    cfg["TRAIN"].update(overrides)
    if attn is not None:
        cfg.setdefault("MODEL", {}).setdefault("PARAMS", {}).setdefault("args", {})
        cfg["MODEL"]["PARAMS"]["args"]["attn_implementation"] = attn
    save_dir.mkdir(parents=True, exist_ok=True)
    tmp = (save_dir / "config.yaml").resolve()
    yaml.safe_dump(cfg, open(tmp, "w"), sort_keys=False)

    print(f"\n=== ablation {cell_name} seed={seed} -> {save_dir} ===", flush=True)
    proc = subprocess.run([sys.executable, "-m", "vulcan.cli.train", "--cfg", str(tmp)],
                          cwd=str(repo_src), env={**os.environ, "PYTHONPATH": str(repo_src)})
    mf = save_dir / "metrics.json"
    if proc.returncode != 0 or not mf.exists():
        print(f"[ablation] {cell_name} seed={seed} failed")
        return None
    m = json.loads(mf.read_text())
    m["cell"] = cell_name
    return m


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--seeds", nargs="+", type=int, default=[3407, 1234, 2025])
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--cells", nargs="+", default=list(CELLS.keys()))
    ap.add_argument("--out", default="output/ablation")
    ap.add_argument("--repo-src", default=None)
    args = ap.parse_args()

    repo_src = Path(args.repo_src) if args.repo_src else (Path(__file__).resolve().parent.parent / "src")
    base = yaml.safe_load(open(args.base))
    base["TRAIN"]["EPOCHS"] = args.epochs
    out = Path(args.out)

    results = []
    for cell in args.cells:
        for seed in args.seeds:
            r = _run(base, cell, CELLS[cell], seed, out / f"{cell}_seed{seed}", repo_src)
            if r:
                results.append(r)
                (out / "all_ips.jsonl").open("a").write(json.dumps(r) + "\n")
    if not results:
        print("[ablation] no runs succeeded")
        return 1

    sys.path.insert(0, str(repo_src))
    from vulcan.framework.stats import bootstrap_ci

    by_cell = {}
    for r in results:
        by_cell.setdefault(r["cell"], []).append(r.get("train_ips", 0.0))

    print("\n================ PERF ABLATION (training IPS) ================")
    clean_ips = None
    summary = {}
    for cell in args.cells:
        if cell not in by_cell:
            continue
        ips = by_cell[cell]
        point, lo, hi = bootstrap_ci(ips, confidence=0.95, n_boot=5000, seed=3407)
        if cell == "clean":
            clean_ips = point
        rel = f"  ({point/clean_ips:.2f}x vs clean)" if clean_ips else ""
        print(f"{cell:<12} n={len(ips)} IPS={point:8.1f}  CI=[{lo:.1f},{hi:.1f}]{rel}")
        summary[cell] = {"ips_mean": point, "ci": [lo, hi], "n": len(ips),
                         "speedup_vs_clean": (point / clean_ips if clean_ips else None)}
    (out / "ablation_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\n[ablation] summary -> {out / 'ablation_summary.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
