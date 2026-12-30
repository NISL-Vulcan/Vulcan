#!/usr/bin/env python3
"""Data preparation: builds the derived splits the experiments read, from
  <data>/datasets/{bigvul,devign}/{train,val,test}.parquet   (scripts/land_datasets.py)
  <data>/primevul_raw/primevul_{train,valid,test}[_paired].jsonl  (official PrimeVul release)

Outputs under <data>/datasets/:
  primevul/{train,val,test}.parquet          official chronological splits
  primevul_paired/{train,val,test}.parquet   official paired (vulnerable/fixed) subsets
  {bigvul,devign,primevul}_regvd/{train,val,test}.jsonl   ReGVD input (code/label + ids)
  bigvul_lq/{train,val,test}.parquet         Big-Vul + PrimeVul verification status and
                                             training-label arms for the label-quality study
  bigvul_temporal/, bigvul_random/           CVE-year split and its size-matched random control
  bigvul_deleaked/, devign_deleaked/         exact-duplicate-free splits

Label-quality arms (train split only; NaN = row excluded from that arm):
  target            original Big-Vul labels (all positives)
  lq_verified       positives kept only if PrimeVul verifies the same function as vulnerable
  lq_rand_s{seed}   the same NUMBER of positives as lq_verified, drawn at random from all
                    original positives (size- and ratio-matched control), one column per seed
Negatives are identical (all Big-Vul negatives) in every arm.

Usage: python scripts/experiments/prepare_data.py --data ~/vulcan/data [--seeds 3407 1234 2025 42 777]
"""
import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

SPLITS = {"train": "train", "val": "valid", "test": "test"}


def norm_code(s) -> str:
    return re.sub(r"\s+", "", str(s))


def load_primevul(raw: Path, paired: bool) -> dict:
    out = {}
    for ours, theirs in SPLITS.items():
        name = f"primevul_{theirs}{'_paired' if paired else ''}.jsonl"
        rows = [json.loads(line) for line in open(raw / name)]
        df = pd.DataFrame(rows)
        df["func_hash"] = df.pop("hash").astype(str)
        df["idx"] = df["idx"].astype(str)
        df["big_vul_idx"] = df["big_vul_idx"].map(lambda v: "" if v is None or v != v else str(int(v)))
        df["CWE ID"] = df.pop("cwe").map(lambda c: ";".join(c) if isinstance(c, list) else str(c))
        df["target"] = df["target"].astype(int)
        out[ours] = df[["func", "target", "commit_id", "project", "CWE ID", "idx",
                        "big_vul_idx", "func_hash"]]
    return out


def write_splits(splits: dict, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = {}
    for name, df in splits.items():
        df.to_parquet(out_dir / f"{name}.parquet", index=False)
        meta[name] = {"n": int(len(df)), "pos": int(df["target"].sum())}
    (out_dir / "metadata.json").write_text(json.dumps(meta, indent=2))
    print(f"[prep] {out_dir.name}: {meta}")


def write_regvd(src_dir: Path, out_dir: Path, code_col: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for name in ("train", "val", "test"):
        df = pd.read_parquet(src_dir / f"{name}.parquet")
        keep = [k for k in ("commit_id", "project", "func_hash", "CVE ID") if k in df.columns]
        with open(out_dir / f"{name}.jsonl", "w") as fp:
            for i, d in enumerate(df.to_dict("records")):
                rec = {"code": d[code_col], "label": int(d["target"]), "idx": i}
                rec.update({k: str(d[k]) for k in keep})
                fp.write(json.dumps(rec) + "\n")
    print(f"[prep] {out_dir.name}: regvd jsonl written")


def build_label_quality(bv_dir: Path, pv_all: pd.DataFrame, out_dir: Path, seeds) -> None:
    bv = {s: pd.read_parquet(bv_dir / f"{s}.parquet") for s in ("train", "val", "test")}
    pv = pv_all.copy()
    pv["key"] = pv["commit_id"].astype(str) + "|" + pv["func"].map(norm_code)
    pv_label = pv.drop_duplicates("key").set_index("key")["target"]
    pv_commits = set(pv["commit_id"].astype(str))
    allbv = pd.concat(bv.values(), ignore_index=True)
    n_vuln = allbv[allbv["target"] == 1].groupby("commit_id").size()
    report = {}
    for name, df in bv.items():
        df = df.copy()
        key = df["commit_id"].astype(str) + "|" + df["processed_func"].map(norm_code)
        pvl = key.map(pv_label)
        status = np.where(df["target"] == 0, "neg",
                 np.where(pvl == 1, "verified_pos",
                 np.where(pvl == 0, "pv_relabeled_neg",
                 np.where(df["commit_id"].astype(str).isin(pv_commits),
                          "unverified_pos_commit_kept", "unverified_pos_commit_absent"))))
        df["pv_status"] = status
        df["n_vuln_funcs_in_commit"] = df["commit_id"].map(n_vuln).fillna(0).astype(int)
        if name == "train":
            pos = df["target"] == 1
            ver = df["pv_status"] == "verified_pos"
            df["lq_verified"] = np.where(~pos, 0.0, np.where(ver, 1.0, np.nan))
            k = int(ver.sum())
            pos_idx = np.flatnonzero(pos.to_numpy())
            for s in seeds:
                rng = np.random.default_rng(int(s))
                keep = set(rng.choice(pos_idx, size=k, replace=False).tolist())
                col = np.where(~pos, 0.0, np.nan)
                col[list(keep)] = 1.0
                df[f"lq_rand_s{s}"] = col
            report["train_positives_all"] = int(pos.sum())
            report["train_positives_verified"] = k
        report[name] = df["pv_status"].value_counts().to_dict()
        bv[name] = df
    write = {n: d for n, d in bv.items()}
    out_dir.mkdir(parents=True, exist_ok=True)
    for n, d in write.items():
        d.to_parquet(out_dir / f"{n}.parquet", index=False)
    vc = n_vuln
    report["vulnerable_commits"] = int(len(vc))
    report["vulnerable_commits_multi_function"] = int((vc > 1).sum())
    (out_dir / "metadata.json").write_text(json.dumps(report, indent=2))
    print(f"[prep] bigvul_lq: {json.dumps(report)}")


def run(cmd):
    print("[prep] $", " ".join(map(str, cmd)), flush=True)
    subprocess.run([str(c) for c in cmd], check=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--seeds", nargs="+", type=int, default=[3407, 1234, 2025, 42, 777])
    ap.add_argument("--skip", nargs="*", default=[])
    args = ap.parse_args()
    data = Path(args.data).expanduser().resolve()
    ds, raw = data / "datasets", data / "primevul_raw"
    scripts = Path(__file__).resolve().parent.parent

    pv = load_primevul(raw, paired=False)
    if "primevul" not in args.skip:
        write_splits(pv, ds / "primevul")
        write_splits(load_primevul(raw, paired=True), ds / "primevul_paired")
    if "regvd" not in args.skip:
        write_regvd(ds / "bigvul", ds / "bigvul_regvd", "processed_func")
        write_regvd(ds / "devign", ds / "devign_regvd", "func")
        write_regvd(ds / "primevul", ds / "primevul_regvd", "func")
        write_regvd(ds / "primevul_paired", ds / "primevul_paired_regvd", "func")
    if "lq" not in args.skip:
        build_label_quality(ds / "bigvul", pd.concat(pv.values(), ignore_index=True),
                            ds / "bigvul_lq", args.seeds)
    py = sys.executable
    if "temporal" not in args.skip:
        run([py, scripts / "prepare_temporal_split.py", "--data", ds / "bigvul",
             "--out", ds / "bigvul_temporal", "--mode", "temporal"])
        run([py, scripts / "prepare_temporal_split.py", "--data", ds / "bigvul",
             "--out", ds / "bigvul_random", "--mode", "random"])
    if "deleak" not in args.skip:
        for name in ("bigvul", "devign"):
            run([py, scripts / "generate_deleaked_splits.py", "--data", ds / name,
                 "--out", ds / f"{name}_deleaked"])
    print("[prep] done")
    return 0


if __name__ == "__main__":
    sys.exit(main())
