#!/usr/bin/env python3
"""Recompute the dataset-similarity figure (fig:similarity) with corrected math.

The earlier figure's D/En values came from an ad-hoc metric script: per-class
min-max-normalized 2-D t-SNE coordinates fed to scipy KL as if they were
probability distributions, with D_intra/En_intra formed by SUMMING the two
per-class terms (which mechanically pins intra/inter ratios near 2.0). This
suite replaces both the space and the estimators:

  space   : the framework embedding used everywhere else —
            deterministic token TF-IDF -> PCA (embed_code, dim=256 -> 64).
  D       : mean pairwise cosine distance. D_intra = the AVERAGE of the two
            within-class means (not their sum); D_inter = the cross-class mean.
  En      : symmetrized relative entropy — mean per-dimension Jensen–Shannon
            divergence (bounded, symmetric; replaces KL-on-coordinates).
            En_inter = JSD(vul, benign); En_intra = average of the split-half
            JSD within each class (seeded halves).
  check   : Gaussian-kernel MMD^2 permutation p-value per dataset (audit only).

Data: Big-Vul + Devign(=CodeXGLUE defect detection) from the local landing;
Draper, ReVeal, D2A, VulDeePecker (sliced into its CWE-119 / CWE-399 halves),
and DiverseVul from their public HuggingFace releases (parquet branch, pinned
by commit in the output provenance). VDET (Mamede et al.) has no public
release we could locate and is omitted.

Run on the data host (network via proxy):
  bash scripts/bg_run.sh sim_suite env HF_HOME=data/.hf_cache \
      python scripts/run_similarity_suite.py --out output/similarity_suite
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from vulcan.framework.similarity import embed_code  # noqa: E402
from vulcan.framework.similarity.similarity_metric import (  # noqa: E402
    jsd_separation, mmd_permutation)
from vulcan.framework.similarity.embedding_pipeline import split_by_label  # noqa: E402

SEED = 3407
LOCAL = Path("data/datasets")

# name -> spec. kind=local: dir with train.parquet; kind=hf: repo + shard list.
SOURCES = {
    "CWE119":     dict(kind="hf", repo="claudios/VulDeePecker",
                       shards=["default/train/0000.parquet"],
                       code="functionSource", label="label",
                       filt=("cwe", "CWE-119")),
    "CWE399":     dict(kind="hf", repo="claudios/VulDeePecker",
                       shards=["default/train/0000.parquet"],
                       code="functionSource", label="label",
                       filt=("cwe", "CWE-399")),
    "Draper":     dict(kind="hf", repo="claudios/Draper",
                       shards=["default/train/0000.parquet",
                               "default/train/0001.parquet"],
                       code="functionSource", label="combine"),
    "DiverseVul": dict(kind="hf", repo="bstee615/diversevul",
                       shards=["default/train/0000.parquet",
                               "default/train/0001.parquet"],
                       code="func", label="target"),
    "Big-Vul":    dict(kind="local", path=LOCAL / "bigvul",
                       code="processed_func", label="target"),
    "D2A":        dict(kind="hf", repo="claudios/D2A",
                       shards=["code/train/0000.parquet"],
                       code="bug_function", label="label"),
    "ReVeal":     dict(kind="hf", repo="claudios/ReVeal",
                       shards=["default/train/0000.parquet"],
                       code="functionSource", label="label"),
    "CodeXGLUE":  dict(kind="local", path=LOCAL / "devign",
                       code="func", label="target"),
}


def load_source(name: str, spec: dict) -> pd.DataFrame:
    if spec["kind"] == "local":
        df = pd.read_parquet(spec["path"] / "train.parquet")
        rev = "local landing (land_datasets.py, seed 3407)"
    else:
        from huggingface_hub import hf_hub_download
        parts, rev = [], None
        for sh in spec["shards"]:
            p = hf_hub_download(spec["repo"], sh, repo_type="dataset",
                                revision="refs/convert/parquet")
            if rev is None:
                rev = Path(p).resolve().parent.name  # snapshot commit hash
            parts.append(pd.read_parquet(p, columns=None))
        df = pd.concat(parts, ignore_index=True)
        rev = f"hf:{spec['repo']}@refs/convert/parquet ({rev})"
    if spec.get("filt"):
        col, val = spec["filt"]
        df = df[df[col].astype(str).str.contains(val, regex=False)]
    df = df[[spec["code"], spec["label"]]].dropna()
    df.columns = ["code", "target"]
    df["target"] = pd.to_numeric(df["target"], errors="coerce")
    df = df.dropna(subset=["target"])
    df = df[df["target"].isin([0, 1])]          # D2A: drop label==-1
    df["target"] = df["target"].astype(int)
    df.attrs["provenance"] = rev
    return df


def sample_per_class(df: pd.DataFrame, cap: int, seed: int) -> pd.DataFrame:
    parts = []
    for lbl in (0, 1):
        sub = df[df["target"] == lbl]
        if len(sub) > cap:
            sub = sub.sample(n=cap, random_state=seed)
        parts.append(sub)
    return pd.concat(parts, ignore_index=True)


def mean_pairwise_cosdist(A: np.ndarray, B: np.ndarray = None) -> float:
    """Mean cosine distance; within one matrix, excludes the self-diagonal."""
    from sklearn.metrics.pairwise import cosine_distances
    if B is None:
        D = cosine_distances(A)
        n = D.shape[0]
        return float((D.sum() - np.trace(D)) / (n * (n - 1))) if n > 1 else 0.0
    return float(cosine_distances(A, B).mean())


def split_half(X: np.ndarray, rng: np.random.Generator):
    idx = rng.permutation(X.shape[0])
    h = X.shape[0] // 2
    return X[idx[:h]], X[idx[h:]]


def analyze(name: str, spec: dict, cap: int, n_perm: int) -> dict:
    df = load_source(name, spec)
    n_vul_all, n_ben_all = int((df.target == 1).sum()), int((df.target == 0).sum())
    df = sample_per_class(df, cap, SEED)
    X = embed_code(df["code"].astype(str).tolist(), dim=256, pca_dim=64, seed=SEED)
    Xv, Xb = split_by_label(X, df["target"].tolist())
    rng = np.random.default_rng(SEED)

    d_intra = 0.5 * (mean_pairwise_cosdist(Xv) + mean_pairwise_cosdist(Xb))
    d_inter = mean_pairwise_cosdist(Xv, Xb)
    v1, v2 = split_half(Xv, rng)
    b1, b2 = split_half(Xb, rng)
    en_intra = 0.5 * (jsd_separation(v1, v2) + jsd_separation(b1, b2))
    en_inter = jsd_separation(Xv, Xb)
    mmd = mmd_permutation(Xv, Xb, n_perm=n_perm, seed=SEED)

    return {
        "provenance": df.attrs.get("provenance", "?"),
        "code_col": spec["code"], "label_col": spec["label"],
        "filter": spec.get("filt"),
        "n_vul_corpus": n_vul_all, "n_benign_corpus": n_ben_all,
        "n_vul": int(Xv.shape[0]), "n_benign": int(Xb.shape[0]),
        "embed_dim": int(X.shape[1]),
        "D_intra": round(d_intra, 5), "D_inter": round(d_inter, 5),
        "D_ratio_inter_over_intra": round(d_inter / d_intra, 4) if d_intra else None,
        "En_intra": round(en_intra, 5), "En_inter": round(en_inter, 5),
        "En_ratio_inter_over_intra": round(en_inter / en_intra, 4) if en_intra else None,
        "mmd2": round(mmd.mmd2, 6), "mmd_p": round(mmd.p_value, 6),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="output/similarity_suite")
    ap.add_argument("--cap", type=int, default=1500, help="per-class sample cap")
    ap.add_argument("--n-perm", type=int, default=1000)
    ap.add_argument("--only", nargs="*", default=None)
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    summary = {
        "_method": ("token TF-IDF(256) -> PCA(64), seed 3407; per-class sample "
                    "cap %d; D = mean pairwise cosine distance (intra = average "
                    "of the two within-class means, inter = cross-class mean); "
                    "En = mean per-dimension Jensen-Shannon divergence (intra = "
                    "average split-half JSD per class); MMD^2 permutation "
                    "p-value as significance audit. VDET omitted: no public "
                    "release located." % args.cap),
        "datasets": {},
    }
    for name, spec in SOURCES.items():
        if args.only and name not in args.only:
            continue
        print(f"[suite] {name} ...", flush=True)
        try:
            summary["datasets"][name] = analyze(name, spec, args.cap, args.n_perm)
            d = summary["datasets"][name]
            print(f"[suite] {name}: D_intra={d['D_intra']} D_inter={d['D_inter']} "
                  f"En_intra={d['En_intra']} En_inter={d['En_inter']} "
                  f"mmd_p={d['mmd_p']} (n={d['n_vul']}+{d['n_benign']})", flush=True)
        except Exception as e:  # noqa: BLE001 — keep the sweep alive per dataset
            summary["datasets"][name] = {"error": str(e)[:300]}
            print(f"[suite] {name}: ERROR {e}", flush=True)
        (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"[suite] wrote {out/'summary.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
