#!/usr/bin/env python3
"""Pre-tokenize every split file referenced by the manifest (one process per file),
so concurrent training jobs hit the token cache instead of re-tokenizing.

Usage: python scripts/experiments/warm_cache.py --manifest configs/experiments/corrected_rerun.jsonl --data ~/vulcan/data -j 24
"""
import argparse
import json
from multiprocessing import Pool
from pathlib import Path


def warm(item):
    arch, path, tok = item
    import yaml
    from vulcan.framework.dataset import get_dataset
    repo = Path(__file__).resolve().parent.parent.parent
    cfg = yaml.safe_load(open(repo / f"configs/experiments/{arch}.yaml"))
    a = cfg["DATASET"]["PARAMS"]["args"]
    for k in ("train_data_file", "eval_data_file", "test_data_file"):
        a[k] = path
    a.pop("ppns", None)
    if tok:
        a["tokenizer_name"] = tok   # backbone substitution (own vocabulary)
    try:
        ds = get_dataset(cfg, "test")
        return f"ok {arch} {path} tok={tok} n={len(ds)}"
    except Exception as e:  # noqa: BLE001
        return f"FAIL {arch} {path}: {e}"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("-j", type=int, default=16)
    args = ap.parse_args()
    data = str(Path(args.data).expanduser().resolve())
    items = set()
    for line in open(args.manifest):
        j = json.loads(line)
        tok = j["args"].get("tokenizer_name")
        files = [j["args"][k] for k in ("train_data_file", "eval_data_file", "test_data_file")]
        files += j.get("extra_test_files") or []
        for f in files:
            items.add((j["arch"], f.replace("${DATA}", data), tok))
    items = sorted(items, key=lambda x: -Path(x[1]).stat().st_size)
    print(f"[warm] {len(items)} files", flush=True)
    with Pool(args.j) as pool:
        for msg in pool.imap_unordered(warm, items):
            print("[warm]", msg, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
