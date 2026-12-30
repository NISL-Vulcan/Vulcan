#!/usr/bin/env python3
"""Forward-pass throughput benchmark, with the measurement
semantics of cli/benchmark.py.

cli/benchmark.py measures throughput and times ONLY the forward pass
(`logits = model(input_x)`, wrapped in torch.cuda.synchronize + perf_counter)
over 3000 steps after 5 warmup steps, and separately records peak CUDA memory.
That is forward-pass throughput (fps) and peak memory -- NOT end-to-end training
IPS. This script re-runs that exact protocol (same 3000/5 counts, same forward-
only timing, same peak-memory readout) but through the working train-path model/
data loaders (cli/benchmark.py is unusable: it top-level imports torch_geometric,
absent from this env), and toggles AMP so the true forward speedup + memory
reduction are attributable.

Run:
  python scripts/run_forward_bench.py --base configs/bigvul_linevul.yaml \
      --amp {on,off} --steps 3000 --warmup 5 --out output/fwdbench/<tag>
Output: <out>/fwd_metrics.json  {fwd_fps, peak_mem_mb, amp, n_steps}
"""
import argparse
import json
import time
from pathlib import Path

import torch
import yaml


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--amp", choices=["on", "off"], required=True)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    import sys
    repo_src = Path(__file__).resolve().parent.parent / "src"
    sys.path.insert(0, str(repo_src))
    from torch.cuda.amp import autocast
    from torch.utils.data import RandomSampler
    from vulcan.framework.model import get_model
    from vulcan.framework.dataset import get_dataset, get_dataloader
    from vulcan.framework.losses import get_loss

    cfg = yaml.safe_load(open(args.base))
    amp = args.amp == "on"
    device = torch.device(cfg["DEVICE"])
    train_cfg, dataset_cfg, model_cfg = cfg["TRAIN"], cfg["DATASET"], cfg["MODEL"]

    trainset = get_dataset(cfg, "train")
    model = get_model(model_cfg).to(device)
    model.train()
    sampler = RandomSampler(trainset)
    loader = get_dataloader(dataset_cfg, "train", trainset,
                            batch_size=train_cfg["BATCH_SIZE"],
                            num_workers=train_cfg.get("NUM_WORKERS", 4), sampler=sampler)
    loss_fn = get_loss(cfg["LOSS"]["NAME"])
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["OPTIMIZER"]["LR"])

    torch.cuda.reset_peak_memory_stats(device)
    # ORIGINAL protocol: time ONLY the forward pass, over `steps` after `warmup`.
    n, pure_fwd_time = 0, 0.0
    done = False
    while not done:
        for input_x, lbl in loader:
            opt.zero_grad(set_to_none=True)
            try:
                input_x = input_x.to(device)
            except Exception:
                pass
            lbl = lbl.to(device)
            n += 1
            with autocast(enabled=amp):
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                logits = model(input_x)
                torch.cuda.synchronize()
                elapsed = time.perf_counter() - t0
                loss = loss_fn(logits, lbl)
            loss.backward()
            opt.step()
            if n > args.warmup:
                pure_fwd_time += elapsed
            if n == args.steps + args.warmup:
                done = True
                break

    fwd_fps = args.steps / pure_fwd_time
    peak_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    res = {"fwd_fps": round(fwd_fps, 2), "peak_mem_mb": round(peak_mb, 1),
           "amp": amp, "n_steps": args.steps,
           "batch_size": train_cfg["BATCH_SIZE"]}
    (out / "fwd_metrics.json").write_text(json.dumps(res, indent=2))
    print(f"[fwdbench] AMP={amp}  forward fps={fwd_fps:.1f}  peak_mem={peak_mb:.0f} MB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
