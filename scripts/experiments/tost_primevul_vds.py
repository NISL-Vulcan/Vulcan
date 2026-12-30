#!/usr/bin/env python3
"""Post hoc analysis of the strict PrimeVul replications: threshold diagnostics and
a TOST on PrimeVul's own threshold-free measure, VD-S.

For every seed directory <runs>/<model>_seed<s>/primevul_cls/predictions.txt (idx, 0/1
prediction at the script's 0.5 threshold, positive-class score) this computes
  * F1 at 0.5 (checked against the test F1 the official script logged), the number of
    functions flagged at 0.5, ROC-AUC and PR-AUC (average precision);
  * VD-S as in PrimeVul's calc_vd_score.py (commit 6f54687): the false-negative rate at the
    largest ROC threshold whose false-positive rate is <= 0.5%;
and tests equivalence of the mean VD-S with the published value (Ding et al., ICSE'25,
Table V, PV->PV: CodeBERT 88.78, UniXcoder 89.21, CodeT5 89.93) within the margin
pre-specified for F1 (0.05 on the 0-1 scale). The VD-S test is post hoc.

Usage: python scripts/experiments/tost_primevul_vds.py --runs <runs_primevul_strict> \
           --labels <primevul_test.jsonl or a predictions jsonl with idx/label> [--out f.json]
"""
import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
from scipy.stats import ttest_1samp
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve

REPO = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO / "src"))
from vulcan.framework.stats.tost import tost_one_sample  # noqa: E402

PUBLISHED_VDS = {"codebert": 0.8878, "unixcoder": 0.8921, "codet5": 0.8993}
DELTA = 0.05
SEEDS = (123456, 3407, 1234, 2025, 42)


def vd_score(scores, gt, target_fpr=0.005):
    """calc_vd_score.calculate_vul_det_score, vectorised."""
    fpr, _, thr = roc_curve(gt, scores)
    valid = np.where(fpr <= target_fpr)[0]
    i = valid[-1] if len(valid) else int(np.abs(fpr - target_fpr).argmin())
    flagged = scores >= thr[i]
    fn = int(((gt == 1) & ~flagged).sum())
    tp = int(((gt == 1) & flagged).sum())
    return (fn / (fn + tp) if fn + tp else 0.0), float(thr[i])


def logged_test_f1(train_log: Path):
    text = train_log.read_text(errors="replace")
    i = text.rfind("***** Test results *****")
    m = re.search(r"test_f1 = ([0-9.eE+-]+)", text[i:]) if i >= 0 else None
    return float(m.group(1)) / 100.0 if m else None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--models", nargs="+", default=list(PUBLISHED_VDS))
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    labels = {}
    for line in open(a.labels):
        r = json.loads(line)
        labels[str(r["idx"])] = int(r["target"] if "target" in r else r["label"])
    runs = Path(a.runs).expanduser()
    res = {"delta": DELTA, "post_hoc": True, "published_vds": PUBLISHED_VDS, "models": {}}
    for model in a.models:
        per_seed = {}
        for s in SEEDS:
            d = runs / f"{model}_seed{s}"
            f = d / "primevul_cls" / "predictions.txt"
            if not f.exists():
                per_seed[s] = None
                continue
            ids, pred, score = [], [], []
            for line in open(f):
                x = line.rstrip("\n").split("\t")
                ids.append(x[0]); pred.append(int(x[1])); score.append(float(x[2]))
            gt = np.array([labels[i] for i in ids])
            pred, score = np.array(pred), np.array(score)
            tp = int(((pred == 1) & (gt == 1)).sum())
            f1 = 2 * tp / max(int(pred.sum()) + int(gt.sum()), 1)
            vds, thr = vd_score(score, gt)
            logged = logged_test_f1(d / "train.log") if (d / "train.log").exists() else None
            per_seed[s] = {"n": len(ids), "positives": int(gt.sum()), "f1_at_0.5": f1,
                           "logged_test_f1": logged, "flagged_at_0.5": int(pred.sum()),
                           "roc_auc": float(roc_auc_score(gt, score)),
                           "pr_auc": float(average_precision_score(gt, score)),
                           "vds": vds, "vds_threshold": thr}
            if logged is not None and abs(f1 - logged) > 0.0006:
                raise SystemExit(f"{model} seed {s}: F1 from predictions {f1:.4f} != logged {logged:.4f}")
        done = [v for v in per_seed.values() if v]
        m = {"per_seed": per_seed, "published_vds": PUBLISHED_VDS[model]}
        if len(done) >= 2:
            v = [x["vds"] for x in done]
            t = tost_one_sample(v, delta=DELTA, reference=PUBLISHED_VDS[model])
            m.update({"n_seeds": len(v), "vds_mean": float(np.mean(v)), "vds_sd": float(np.std(v, ddof=1)),
                      "vds_range": [min(v), max(v)], "diff": t.mean_diff, "ci90": [t.ci_low, t.ci_high],
                      "p_tost": t.p_value, "equivalent": bool(t.equivalent),
                      "p_two_sided": float(ttest_1samp(v, PUBLISHED_VDS[model]).pvalue)})
            print(f"{model:9s} VD-S {100 * np.mean(v):.2f} (sd {100 * np.std(v, ddof=1):.2f}, "
                  f"{100 * min(v):.2f}-{100 * max(v):.2f}, n={len(v)}) vs {100 * PUBLISHED_VDS[model]:.2f}: "
                  f"diff {100 * t.mean_diff:+.2f}, 90% CI [{100 * t.ci_low:+.2f}, {100 * t.ci_high:+.2f}], "
                  f"p={t.p_value:.2g} -> {'EQUIVALENT' if t.equivalent else 'not shown equivalent'}; "
                  f"two-sided p={m['p_two_sided']:.3g}")
            for s, x in per_seed.items():
                if x:
                    print(f"    seed {s:6d}: F1@0.5 {100 * x['f1_at_0.5']:5.2f} flagged {x['flagged_at_0.5']:4d} "
                          f"PR-AUC {100 * x['pr_auc']:5.2f} ROC-AUC {x['roc_auc']:.3f} VD-S {100 * x['vds']:5.2f}")
        else:
            print(f"{model:9s}: predictions for {len(done)} seed(s) only")
        res["models"][model] = m
    out = Path(a.out).expanduser() if a.out else runs / "tost_summary_vds.json"
    out.write_text(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
