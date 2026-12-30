#!/usr/bin/env python3
"""TOST for the strict official-protocol PrimeVul replication.

Reads the test metrics that DLVulDet/PrimeVul os_expr/run_ft.py logs after
"***** Test results *****" for every seed directory, and tests equivalence of the mean
vulnerable-class F1 with the published value (Ding et al., ICSE'25, Table V: CodeBERT,
PrimeVul -> PrimeVul, F1 20.86) within the paper's pre-registered margin (delta = 0.05 F1).

Usage: python scripts/experiments/tost_primevul_strict.py --runs ~/vulcan/runs_primevul_strict
"""
import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO / "src"))
from vulcan.framework.stats.tost import tost_one_sample  # noqa: E402

PUBLISHED_F1 = 0.2086
DELTA = 0.05
KEYS = ("test_acc", "test_prec", "test_recall", "test_f1", "test_fpr", "test_fnr", "test_tnr")


def parse_log(path: Path):
    text = path.read_text(errors="replace")
    i = text.rfind("***** Test results *****")
    if i < 0:
        return None
    out = {}
    for k in KEYS:
        m = re.search(rf"{k} = ([0-9.eE+-]+)", text[i:])
        if m:
            out[k] = float(m.group(1))
    best = re.findall(r"Best f1:([0-9.]+)", text)
    out["best_val_f1"] = float(best[-1]) if best else None
    # run_ft.py's calculate_metrics returns percentages (round(x, 4) * 100); use fractions
    for k in list(KEYS) + ["best_val_f1"]:
        if out.get(k) is not None:
            out[k] = out[k] / 100.0
    return out if "test_f1" in out else None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--out", default=None)
    # the same test for other models (UniXcoder 0.2143, CodeT5 0.197, Table V)
    ap.add_argument("--prefix", default="codebert_seed", help="seed directory prefix")
    ap.add_argument("--published", type=float, default=PUBLISHED_F1)
    ap.add_argument("--label", default="CodeBERT")
    a = ap.parse_args()
    runs = Path(a.runs).expanduser()
    seeds = {}
    for d in sorted(runs.glob(f"{a.prefix}*")):
        r = parse_log(d / "train.log") if (d / "train.log").exists() else None
        seeds[d.name.replace(a.prefix, "")] = r
    done = {s: r for s, r in seeds.items() if r}
    print(f"[tost] {a.label}: seeds with test results: {sorted(done)}; missing: {sorted(set(seeds) - set(done))}")
    res = {"model": a.label, "published_f1": a.published, "delta": DELTA, "per_seed": seeds}
    if len(done) >= 2:
        f1 = [r["test_f1"] for r in done.values()]
        t = tost_one_sample(f1, delta=DELTA, reference=a.published)
        res.update({"n": len(f1), "f1_mean": float(np.mean(f1)), "f1_sd": float(np.std(f1, ddof=1)),
                    "diff": t.mean_diff, "ci90": [t.ci_low, t.ci_high], "p": t.p_value,
                    "equivalent": t.equivalent})
        print(f"[tost] {a.label} PV->PV F1 mean {np.mean(f1):.4f} (sd {np.std(f1, ddof=1):.4f}, n={len(f1)}) vs "
              f"published {a.published}: diff {t.mean_diff:+.4f}, 90% CI [{t.ci_low:+.4f}, {t.ci_high:+.4f}], "
              f"p={t.p_value:.3g} -> {'EQUIVALENT' if t.equivalent else 'not shown equivalent'} (delta {DELTA})")
    default_name = "tost_summary.json" if a.prefix == "codebert_seed" else f"tost_summary_{a.label}.json"
    out = Path(a.out).expanduser() if a.out else runs / default_name
    out.write_text(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
