#!/usr/bin/env python3
"""RQ1 same-convention TOST: reproduced test-set *vulnerable-class* F1 vs
published anchors (all of which are positive-class P/R/F1).

Motivation: the original tost_reproduction_fidelity.json compared macro-F1
(metrics.py average=macro) against anchors that are vulnerable-class F1
(LineVul/Croft use sklearn binary, pos_label=1). That was a cross-convention
comparison. This re-runs the identical TOST (same anchors, same delta=0.05,
same bootstrap/tost implementation) on per-seed test-set vulnerable-class F1
produced by the test_f1_pos field of the rq1_f1pos_* reruns (ppns=1.0, 5 seeds,
class-weighted; same training path as the wfull sweep). The unprefixed f1_pos
field is validation-set F1 and must not be used against published test anchors.

Output: output/tost_reproduction_fidelity_posclass.json
"""
import json
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from vulcan.framework.stats import bootstrap_ci, tost_one_sample  # noqa: E402

SEEDS = [42, 1234, 2025, 3407, 777]


def seed_test_f1pos(run_dir, prefix):
    vals, macro = [], []
    for s in SEEDS:
        m = json.load(open(run_dir / f"{prefix}__ppns1p0_seed{s}" / "metrics.json"))
        missing = {"test_f1_pos", "test_f1", "test_file"} - m.keys()
        if missing:
            raise KeyError(f"seed {s} lacks required test fields: {sorted(missing)}")
        vals.append(float(m["test_f1_pos"]))
        macro.append(float(m["test_f1"]))
    return vals, macro


def cell(seed_f1s, published, delta, source):
    arr = np.asarray(seed_f1s, float)
    _, lo, hi = bootstrap_ci(arr, statistic=np.mean, confidence=0.95)
    t = tost_one_sample(arr, delta=delta, reference=published)
    return {
        "reproduced_f1_posclass": round(float(arr.mean()), 4),
        "ci": [round(float(lo), 4), round(float(hi), 4)],
        "n_seeds": int(arr.size),
        "seed_f1s_posclass": [round(float(x), 6) for x in seed_f1s],
        "published_f1": published,
        "delta": delta,
        "source": source,
        "equivalent": bool(t.equivalent),
        "tost_p": float(f"{t.p_value:.6g}"),
        "tost_ci90": [round(float(t.ci_low), 4), round(float(t.ci_high), 4)],
        "tost": str(t),
    }


def main():
    bx, bx_macro = seed_test_f1pos(ROOT / "output" / "rq1_f1pos_bigvul", "bigvul_linevul_weighted")
    dv, dv_macro = seed_test_f1pos(ROOT / "output" / "rq1_f1pos_devign", "devign_linevul_weighted")
    bx_macro_mean = float(np.mean(bx_macro))
    dv_macro_mean = float(np.mean(dv_macro))
    out = {
        "_note": ("RQ1 same-convention TOST: reproduced TEST-SET VULNERABLE-CLASS "
                  "F1 vs published anchors (all positive-class). Per-seed "
                  "test_f1_pos from rq1_f1pos_* reruns (ppns=1.0, 5 seeds, "
                  "class-weighted, same training path as sweep_*_wfull). "
                  "delta=0.05."),
        "_metric_field": "test_f1_pos",
        "_evaluation_split": "test",
        "_macro_crosscheck": ("test-set macro-F1 from the same reruns, reported "
                              "only to distinguish the metric conventions: "
                              "bigvul_test_macro_mean=%.4f devign_test_macro_mean=%.4f"
                              % (bx_macro_mean, dv_macro_mean)),
        "_bigvul_test_macro_seed_f1s": [round(x, 6) for x in bx_macro],
        "_devign_test_macro_seed_f1s": [round(x, 6) for x in dv_macro],
        "bigvul_linevul": cell(
            bx, 0.91, 0.05,
            "LineVul original (Fu & Tantithamthavorn, MSR'22) test-set vulnerable-class F1=0.91"),
        "bigvul_linevul_croft_derived": cell(
            bx, 0.8354, 0.05,
            "Croft ICSE'23 Table V Big-Vul with-dup P=0.920/R=0.765 -> vuln-class F1=0.8354"),
        "devign_linevul_croft_consistency": cell(
            dv, 0.5957, 0.05,
            "Croft ICSE'23 Table VI Devign all-inconsistent(original) "
            "P=0.625/R=0.569 -> vuln-class F1=0.5957"),
        "devign_linevul_croft_uniqueness": cell(
            dv, 0.5253, 0.05,
            "Croft ICSE'23 Table V Devign with-dup P=0.680/R=0.428 -> vuln-class F1=0.5253"),
    }
    p = ROOT / "output" / "tost_reproduction_fidelity_posclass.json"
    p.write_text(json.dumps(out, indent=2))
    print("wrote", p)
    print("TEST macro-F1: bigvul=%.4f  devign=%.4f"
          % (bx_macro_mean, dv_macro_mean))
    for k, v in out.items():
        if k.startswith("_"):
            continue
        verdict = "EQUIV" if v["equivalent"] else "NOT-equiv"
        print("%-38s posF1=%.4f vs %s -> %s (p=%s, 90%%CI=%s)"
              % (k, v["reproduced_f1_posclass"], v["published_f1"], verdict,
                 v["tost_p"], v["tost_ci90"]))


if __name__ == "__main__":
    main()
