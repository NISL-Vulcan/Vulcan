#!/usr/bin/env python3
"""Resumable, multi-GPU job queue for an experiment manifest.

Each worker slot is pinned to one device and pulls the next job that has no
metrics.json and no live lock. Several hosts can run the same manifest against
their own output roots and the results are merged afterwards (job ids are
unique), or a host can take a disjoint subset with --groups / --match / --shard.

Usage (4 GPUs x 2 slots):
  python scripts/experiments/run_queue.py --manifest configs/experiments/corrected_rerun.jsonl \
      --data ~/vulcan/data --out ~/vulcan/runs --device cuda --gpus 0 1 2 3 --per-gpu 2
Local Mac (MPS, one slot):
  python scripts/experiments/run_queue.py ... --device mps --gpus 0 --per-gpu 1 --match devign
"""
import argparse
import copy
import json
import os
import re
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

import yaml

_lock = threading.Lock()


def load_jobs(path, groups, match, shard, exclude=None):
    jobs = [json.loads(l) for l in open(path) if l.strip()]
    if groups:
        jobs = [j for j in jobs if j["group"] in groups]
    if match:
        rx = re.compile(match)
        jobs = [j for j in jobs if rx.search(j["id"])]
    if exclude:
        rx = re.compile(exclude)
        jobs = [j for j in jobs if not rx.search(j["id"])]
    if shard:
        k, n = map(int, shard.split("/"))
        jobs = [j for i, j in enumerate(jobs) if i % n == k]
    return sorted(jobs, key=lambda j: j["priority"])


def build_cfg(job, repo, data, out, device):
    cfg = yaml.safe_load(open(repo / job["base"]))
    cfg = copy.deepcopy(cfg)
    save = out / job["id"]
    cfg["DEVICE"] = device
    cfg["SAVE_DIR"] = str(save)
    cfg["SEED"] = int(job["seed"])
    cfg["DETERMINISTIC"] = True
    a = cfg["DATASET"]["PARAMS"]["args"]
    for k, v in job["args"].items():
        if isinstance(v, str):
            v = v.replace("${DATA}", str(data))
        if k == "ppns" and v is None:
            a.pop("ppns", None)          # native: no resampling
            continue
        a[k] = v
    # backbone substitution: override MODEL.PARAMS.args, e.g. model_name_or_path
    for k, v in (job.get("model_args") or {}).items():
        cfg["MODEL"]["PARAMS"]["args"][k] = v
    for path, v in (job.get("cfg_set") or {}).items():  # dotted config overrides
        node = cfg
        *head, last = path.split(".")
        for h in head:
            node = node[h]
        node[last] = v
    extra = job.get("extra_test_files") or []
    if extra:
        cfg.setdefault("EVAL", {})["EXTRA_TEST_FILES"] = [p.replace("${DATA}", str(data)) for p in extra]
    if device == "mps":
        cfg["TRAIN"]["NUM_WORKERS"] = 0
    return cfg, save


def claim(save: Path) -> bool:
    save.mkdir(parents=True, exist_ok=True)
    if (save / "metrics.json").exists():
        return False
    lock = save / ".running"
    try:
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        os.write(fd, f"{socket.gethostname()} {os.getpid()} {time.time()}".encode())
        os.close(fd)
        return True
    except FileExistsError:
        return False


def worker(slot, gpu, jobs, args, repo, data, out, state):
    while True:
        with _lock:
            job = None
            while state["i"] < len(jobs):
                cand = jobs[state["i"]]
                state["i"] += 1
                _, save = build_cfg(cand, repo, data, out, args.device)
                if claim(save):
                    job = cand
                    break
        if job is None:
            return
        cfg, save = build_cfg(job, repo, data, out, args.device)
        (save / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
        (save / "job.json").write_text(json.dumps(job, indent=2))
        env = {**os.environ, "PYTHONPATH": str(repo / "src"),
               "CUBLAS_WORKSPACE_CONFIG": ":4096:8", "TOKENIZERS_PARALLELISM": "false"}
        # Cap CPU threads per job: with many concurrent jobs the default (one
        # BLAS/OpenMP thread per core in every process) oversubscribes the CPU and
        # starves the dataloaders and ReGVD's CPU-side graph construction.
        if args.threads > 0:
            for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                      "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
                env[k] = str(args.threads)
        if args.device == "cuda":
            env["CUDA_VISIBLE_DEVICES"] = str(gpu)
        t0 = time.time()
        print(f"[slot{slot} gpu{gpu}] START {job['id']}", flush=True)
        with open(save / "train.log", "w") as log:
            rc = subprocess.run([sys.executable, "-m", "vulcan.cli.train", "--cfg",
                                 str(save / "config.yaml")], cwd=str(repo), env=env,
                                stdout=log, stderr=subprocess.STDOUT).returncode
        ok = rc == 0 and (save / "metrics.json").exists()
        (save / ".running").unlink(missing_ok=True)
        if not ok:
            (save / "FAILED").write_text(f"rc={rc}\n")
        dt = (time.time() - t0) / 60
        with _lock:
            state["done" if ok else "failed"] += 1
            with open(out / "_queue_log.jsonl", "a") as fp:
                fp.write(json.dumps({"id": job["id"], "ok": ok, "rc": rc, "minutes": round(dt, 2),
                                     "host": socket.gethostname(), "gpu": gpu, "t": time.time()}) + "\n")
        print(f"[slot{slot} gpu{gpu}] {'DONE' if ok else 'FAIL'} {job['id']} ({dt:.1f} min)", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda", choices=["cuda", "mps", "cpu"])
    ap.add_argument("--gpus", nargs="+", type=int, default=[0])
    ap.add_argument("--per-gpu", type=int, default=1)
    ap.add_argument("--groups", nargs="*", default=None)
    ap.add_argument("--match", default=None, help="regex on job id")
    ap.add_argument("--exclude", default=None, help="regex on job id to skip")
    ap.add_argument("--shard", default=None, help="k/n: take every n-th job starting at k")
    ap.add_argument("--threads", type=int, default=3,
                    help="OMP/MKL/OpenBLAS threads per job (0 = library default)")
    ap.add_argument("--clear-stale", action="store_true",
                    help="remove .running locks left by crashed runs on THIS host's output root")
    ap.add_argument("--clear-skip", action="store_true",
                    help="remove 'SKIP ...' placeholder locks of the SELECTED jobs so that they run")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    repo = Path(__file__).resolve().parent.parent.parent
    data = Path(args.data).expanduser().resolve()
    out = Path(args.out).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    jobs = load_jobs(args.manifest, args.groups, args.match, args.shard, args.exclude)
    if args.clear_stale:
        for lock in out.rglob(".running"):
            lock.unlink()
            for f in ("FAILED",):
                (lock.parent / f).unlink(missing_ok=True)
    if args.clear_skip:
        for j in jobs:
            lock = out / j["id"] / ".running"
            if lock.exists() and lock.read_text().startswith("SKIP"):
                lock.unlink()
                print(f"[queue] cleared SKIP lock: {j['id']}", flush=True)
    todo =[j for j in jobs if not (out / j["id"] / "metrics.json").exists()]
    print(f"[queue] {len(jobs)} jobs selected, {len(todo)} without results; "
          f"device={args.device} gpus={args.gpus} x{args.per_gpu}", flush=True)
    if args.dry_run:
        for j in todo[:20]:
            print("  ", j["id"])
        return 0
    state = {"i": 0, "done": 0, "failed": 0}
    threads = []
    slot = 0
    for g in args.gpus:
        for _ in range(args.per_gpu):
            t = threading.Thread(target=worker, args=(slot, g, todo, args, repo, data, out, state))
            t.start()
            threads.append(t)
            slot += 1
            time.sleep(2)
    for t in threads:
        t.join()
    print(f"[queue] finished: done={state['done']} failed={state['failed']}", flush=True)
    return 0 if state["failed"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
