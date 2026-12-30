#!/usr/bin/env python3
"""Refresh the statistics artifacts behind the paper's statistical claims.

Regenerates two groups of artifacts:
  1. output/tost_reproduction_fidelity.json was stale (n=3-era aggregates:
     bigvul 0.7701, devign 0.6226 NOT-equivalent p=0.054) while the paper and
     the n=5 reaggregated collapse summaries say 0.778 / 0.625 (equivalent
     p=0.003 vs the registered 0.651 anchor). Regenerates all cells at n=5.
  2. The Wilcoxon p-values reported in the paper (backbone swap
     p=0.098/0.639; GNN balanced-vs-extreme p=0.125/0.0625) had no on-disk
     artifact. Materializes both.

Inputs: output/_stats_inputs/<name>.json (copied collapse summaries from the
run host) with fallback to output/<name>/collapse_summary.json, so the same
script also runs on the run host directly.

Run:   conda run -n vuln python scripts/refresh_stats_artifacts.py
Then:  scp output/{tost_reproduction_fidelity,f7_wilcoxon,f1_gnn_wilcoxon}.json \
           the run host's output/

Published anchors and the pre-registered margin delta=0.05 come from
configs/published_baselines.yaml; see that file for source provenance.
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from vulcan.framework.stats import bootstrap_ci, tost_one_sample  # noqa: E402
from vulcan.framework.stats.wilcoxon import wilcoxon_signed_rank  # noqa: E402


def load_summary(name: str) -> dict:
    for p in (ROOT / "output" / "_stats_inputs" / f"{name}.json",
              ROOT / "output" / name / "collapse_summary.json"):
        if p.exists():
            return json.loads(p.read_text())
    raise FileNotFoundError(f"no collapse summary for {name}")


def rows(summary: dict, key_substr: str):
    for cfg, rs in summary.items():
        if key_substr in cfg and isinstance(rs, list):
            return cfg, rs
    raise KeyError(key_substr)


def f1s_at(rs, ppns: float):
    for r in rs:
        if abs(float(r["ppns"]) - ppns) < 1e-9:
            return [float(x) for x in r["f1s"]]
    raise KeyError(ppns)


def fidelity_cell(seed_f1s, published: float, delta: float, source: str) -> dict:
    arr = np.asarray(seed_f1s, float)
    _, lo, hi = bootstrap_ci(arr, statistic=np.mean, confidence=0.95)
    t = tost_one_sample(arr, delta=delta, reference=published)
    return {
        "reproduced_f1": round(float(arr.mean()), 4),
        "ci": [round(float(lo), 4), round(float(hi), 4)],
        "n_seeds": int(arr.size),
        "seed_f1s": [round(float(x), 6) for x in seed_f1s],
        "published_f1": published,
        "delta": delta,
        "source": source,
        "equivalent": bool(t.equivalent),
        "tost_p": float(f"{t.p_value:.6g}"),
        "tost_ci90": [round(float(t.ci_low), 4), round(float(t.ci_high), 4)],
        "tost": str(t),
    }


def backbone_wilcoxon(summary_name, cb_key, gcb_key, ppns_list, dataset, note=""):
    s = load_summary(summary_name)
    cb_cfg, cb_rows = rows(s, cb_key)
    gcb_cfg, gcb_rows = rows(s, gcb_key)
    cb, gcb, pairs = [], [], []
    for p in ppns_list:
        a, b = f1s_at(cb_rows, p), f1s_at(gcb_rows, p)
        if len(a) != len(b):
            raise ValueError(f"seed count mismatch at ppns={p}: {len(a)} vs {len(b)}")
        for i, (x, y) in enumerate(zip(a, b)):
            cb.append(x)
            gcb.append(y)
            pairs.append({"ppns": p, "seed_index": i,
                          "codebert_f1": x, "graphcodebert_f1": y})
    w = wilcoxon_signed_rank(gcb, cb)
    return {
        "dataset": dataset,
        "arm_means": {cb_cfg: round(float(np.mean(cb)), 4),
                      gcb_cfg: round(float(np.mean(gcb)), 4)},
        "ppns_points": ppns_list,
        "n_pairs": w.n,
        "pairing": "matched (ppns, seed-index) runs from the same collapse summary",
        "wilcoxon_stat": w.statistic,
        "p_value": float(f"{w.p_value:.6g}"),
        "median_diff_graphcodebert_minus_codebert": round(w.effect, 6),
        "significant": w.significant,
        "note": note,
        "pairs": pairs,
    }


def gnn_wilcoxon(name, dataset):
    s = load_summary(name)
    lists = [(cfg, rs) for cfg, rs in s.items() if isinstance(rs, list)]
    assert len(lists) == 1, f"{name}: expected exactly one config, got {len(lists)}"
    cfg, rs = lists[0]
    a, b = f1s_at(rs, 1.0), f1s_at(rs, 0.05)
    w = wilcoxon_signed_rank(a, b)
    return {
        "dataset": dataset,
        "config": cfg,
        "balanced_ppns1_f1s": a,
        "extreme_ppns0p05_f1s": b,
        "n_pairs": w.n,
        "pairing": "matched seed-index within the same collapse summary",
        "wilcoxon_stat": w.statistic,
        "p_value": float(f"{w.p_value:.6g}"),
        "median_diff_balanced_minus_extreme": round(w.effect, 6),
        "significant": w.significant,
    }


def main() -> int:
    out = ROOT / "output"
    out.mkdir(exist_ok=True)

    # ---- 1. reproduction fidelity (n=5 refresh) -----------------------------
    bx = f1s_at(rows(load_summary("sweep_bigvul_wfull"), "bigvul_linevul")[1], 1.0)
    dv = f1s_at(rows(load_summary("sweep_devign_wfull"), "devign_linevul")[1], 1.0)
    fidelity = {
        "_note": ("n=5 refresh of the previously stale n=3 report; per-seed F1 "
                  "from the *_wfull collapse summaries at ppns=1.0 "
                  "(class-weighted training). delta=0.05 pre-registered in "
                  "configs/published_baselines.yaml."),
        "_anchor_history": (
            "The originally registered Devign reference score "
            "0.651 (CodeBERT-ft, arXiv:2603.13384v1 'VulnAgent-X' Table 1) was "
            "WITHDRAWN because that version's own threats-to-validity section "
            "discloses 'illustrative numbers are placeholders (not empirical "
            "claims)', and its v3 revision (retitled VulnAgent-R2) drops the "
            "CodeBERT row entirely. Replaced with peer-reviewed anchors derived "
            "from Croft et al., ICSE 2023 (croft2023data), who evaluated the "
            "same LineVul model on the same original datasets (5 runs, random "
            "80:10:10): F1 derived as 2PR/(P+R) from their reported "
            "precision/recall. The previously listed 0.272 'independent "
            "de-leaked re-evaluation' could not be traced to a citable source "
            "and is no longer used anywhere."),
        "bigvul_linevul": fidelity_cell(
            bx, 0.91, 0.05,
            "LineVul original (Fu & Tantithamthavorn, MSR'22), DOI 10.1145/3524842.3528452"),
        "bigvul_linevul_croft_derived": fidelity_cell(
            bx, 0.8354, 0.05,
            "Croft et al. ICSE'23 Table V, Big-Vul with-duplication "
            "P=0.920/R=0.765 -> derived F1=0.8354 (croft2023data)"),
        "devign_linevul_croft_consistency": fidelity_cell(
            dv, 0.5957, 0.05,
            "Croft et al. ICSE'23 Table VI, Devign all-inconsistent(original) "
            "P=0.625/R=0.569 -> derived F1=0.5957; closest-matching setup "
            "(original data, LineVul, 5 runs) (croft2023data)"),
        "devign_linevul_croft_uniqueness": fidelity_cell(
            dv, 0.5253, 0.05,
            "Croft et al. ICSE'23 Table V, Devign with-duplication "
            "P=0.680/R=0.428 -> derived F1=0.5253 (croft2023data)"),
        "devign_linevul_anchor_withdrawn_0651": fidelity_cell(
            dv, 0.651, 0.05,
            "WITHDRAWN anchor, kept for audit trail only — see _anchor_history"),
    }
    (out / "tost_reproduction_fidelity.json").write_text(json.dumps(fidelity, indent=2))

    # ---- 2. backbone-swap Wilcoxon ---------------------------------------
    f7 = {
        "_claim": ("RQ2: graph-enhanced backbone (GraphCodeBERT) shows no "
                   "statistically significant advantage over CodeBERT under a "
                   "backbone-only swap within the same detector"),
        "bigvul": backbone_wilcoxon(
            "sweep_repr", "bigvul_codebert", "bigvul_graphcodebert",
            [1.0, 0.5, 0.2], "bigvul",
            note=("ppns 0.1/0.05 excluded: both arms collapse to the 0.4871 "
                  "majority-class floor (unweighted); n=3 seeds per point")),
        "devign": backbone_wilcoxon(
            "devign_repr_w", "devign_codebert_w", "devign_graphcodebert_w",
            [1.0, 0.5, 0.2], "devign",
            note="class-weighted arm; n=5 seeds per point"),
    }
    (out / "f7_wilcoxon.json").write_text(json.dumps(f7, indent=2))

    # ---- 3. GNN balanced-vs-extreme Wilcoxon -----------------------------
    f1gnn = {
        "_claim": ("RQ2: ReGVD (GNN) balanced (ppns=1.0) vs extreme "
                   "imbalance (ppns=0.05) F1 differences are not significant "
                   "-> GNN is far less PPNS-sensitive than the Transformer"),
        "bigvul_gnn": gnn_wilcoxon("regvd_collapse", "bigvul"),
        "devign_gnn": gnn_wilcoxon("regvd_collapse_devign", "devign"),
    }
    (out / "f1_gnn_wilcoxon.json").write_text(json.dumps(f1gnn, indent=2))

    # ---- human summary -------------------------------------------------------
    print("=== tost_reproduction_fidelity.json (n=5) ===")
    for k, v in fidelity.items():
        if k.startswith("_"):
            continue
        print(f"  {k}: reproduced={v['reproduced_f1']} CI95={v['ci']} "
              f"vs {v['published_f1']} -> {'EQUIVALENT' if v['equivalent'] else 'NOT equivalent'} "
              f"(p={v['tost_p']}, 90%CI={v['tost_ci90']})")
    print("=== f7_wilcoxon.json ===")
    for k in ("bigvul", "devign"):
        v = f7[k]
        print(f"  {k}: arms={v['arm_means']} n_pairs={v['n_pairs']} "
              f"p={v['p_value']} ({'sig' if v['significant'] else 'n.s.'})")
    print("=== f1_gnn_wilcoxon.json ===")
    for k in ("bigvul_gnn", "devign_gnn"):
        v = f1gnn[k]
        print(f"  {k}: n_pairs={v['n_pairs']} p={v['p_value']} "
              f"({'sig' if v['significant'] else 'n.s.'}) "
              f"median_diff={v['median_diff_balanced_minus_extreme']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
