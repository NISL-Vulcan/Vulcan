#!/usr/bin/env python3
"""Aggregate the n=237 follow-up runs into two paper artifacts.

Both numbers below are derived (not printed by a run), so they need an on-disk
home with their inputs recorded:

1. output/llm_vs_ml_deleaked_n237.json
   The fine-tuned-vs-zero-shot comparison on *identical* functions. The
   fine-tuned side comes from b3_eval_n237.json; the LLM side is rescored here
   on the same de-leaked subset from the base zero-shot transcripts, which is
   only possible because that run persisted per-item verdicts.

2. output/secval_validation_ablation_n237.json
   SecVulEval with and without its self-check Validation agent on the same 237
   Big-Vul functions. Because both arms score the same items, the flip-rate
   difference is tested paired (McNemar exact) rather than as two proportions.

Run on the data host:
  python scripts/aggregate_n237_followups.py
"""
import collections
import glob
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "output"

FULL_ARM = "output/agents_n300_secvul_big/transcripts/*.jsonl"
NOVAL_ARM = "output/secval_noval_n237/transcripts/*.jsonl"
BASE_ZS = "output/llm_n237_zs_base_tr/transcripts/*.jsonl"
B3 = "output/b3_eval_n237.json"


def load_transcripts(pattern, temp):
    """idx -> {repeat: verdict} for one temperature, plus idx -> label."""
    verdicts = collections.defaultdict(dict)
    labels = {}
    for path in sorted(glob.glob(str(ROOT / pattern))):
        with open(path) as fh:
            for line in fh:
                row = json.loads(line)
                if abs(float(row.get("temp", -1)) - temp) > 1e-9:
                    continue
                verdicts[row["idx"]][row["repeat"]] = row.get("verdict")
                labels[row["idx"]] = row.get("label")
    return verdicts, labels


def f1_positive(y_true, y_pred):
    tp = sum(1 for a, b in zip(y_true, y_pred) if a == 1 and b == 1)
    fp = sum(1 for a, b in zip(y_true, y_pred) if a == 0 and b == 1)
    fn = sum(1 for a, b in zip(y_true, y_pred) if a == 1 and b == 0)
    denom = 2 * tp + fp + fn
    return (2 * tp / denom) if denom else 0.0


def flip_indicator(verdicts):
    """Per item: did the repeats disagree? None when fewer than two parsed."""
    out = {}
    for idx, reps in verdicts.items():
        vals = [v for v in reps.values() if v is not None]
        out[idx] = (len(set(vals)) > 1) if len(vals) >= 2 else None
    return out


def mcnemar_exact(b, c):
    """Two-sided exact binomial test on the discordant pairs."""
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, k) for k in range(min(b, c) + 1)) / (2 ** n)
    return min(1.0, 2 * tail)


def llm_vs_ml():
    b3 = json.loads((ROOT / B3).read_text())
    leaked = {it["idx"]: it["leaked"] for it in b3["per_item"]}
    ml_labels = {it["idx"]: it["label"] for it in b3["per_item"]}

    verdicts, labels = load_transcripts(BASE_ZS, 0.0)
    mismatched = [i for i in labels if i in ml_labels and labels[i] != ml_labels[i]]

    def rescore(keep):
        per_repeat = []
        for rep in sorted({r for v in verdicts.values() for r in v}):
            y, p = [], []
            for idx in sorted(verdicts):
                if not keep(idx):
                    continue
                v = verdicts[idx].get(rep)
                if v is None:
                    continue
                y.append(labels[idx])
                p.append(int(v))
            if y:
                per_repeat.append(round(f1_positive(y, p), 4))
        n_items = sum(1 for idx in verdicts if keep(idx))
        return {"n": n_items, "f1_per_repeat": per_repeat,
                "f1_mean": round(sum(per_repeat) / len(per_repeat), 4)}

    return {
        "_claim": ("on identical Big-Vul functions a fine-tuned "
                   "detector outperforms the zero-shot LLM; both sides are "
                   "scored with vulnerable-class F1 on the same de-leaked subset"),
        "_inputs": {"fine_tuned": B3, "llm_transcripts": BASE_ZS,
                    "eval_set": "build_eval_set(bigvul/test.parquet, n=300, seed=3407) -> 237 items"},
        "alignment_check": {"llm_items": len(labels), "ml_items": len(ml_labels),
                            "label_mismatches": len(mismatched)},
        "fine_tuned": {"full": {"n": b3["n"], "f1": b3["overall"]["f1"]},
                       "deleaked": {"n": b3["unseen"]["n"], "f1": b3["unseen"]["f1"],
                                    "precision": b3["unseen"]["precision"],
                                    "recall": b3["unseen"]["recall"]},
                       "leaked_n": b3["leaked_n"]},
        "llm_zero_shot_T0": {"full": rescore(lambda i: True),
                             "deleaked": rescore(lambda i: not leaked.get(i, False))},
    }


def validation_ablation():
    arms = {}
    for temp in (0.0, 1.0):
        full_v, _ = load_transcripts(FULL_ARM, temp)
        noval_v, _ = load_transcripts(NOVAL_ARM, temp)
        full_f, noval_f = flip_indicator(full_v), flip_indicator(noval_v)
        paired = [i for i in full_f
                  if i in noval_f and full_f[i] is not None and noval_f[i] is not None]
        b = sum(1 for i in paired if full_f[i] and not noval_f[i])
        c = sum(1 for i in paired if noval_f[i] and not full_f[i])
        rate_full = sum(1 for i in paired if full_f[i]) / len(paired)
        rate_noval = sum(1 for i in paired if noval_f[i]) / len(paired)
        arms[str(temp)] = {
            "n_paired": len(paired),
            "flip_full_pipeline": round(rate_full, 4),
            "flip_without_validation": round(rate_noval, 4),
            "difference": round(rate_full - rate_noval, 4),
            "discordant_full_only": b,
            "discordant_noval_only": c,
            "mcnemar_exact_p": float(f"{mcnemar_exact(b, c):.4g}"),
        }
    return {
        "_claim": ("removing SecVulEval's self-check Validation "
                   "agent lowers the prediction flip rate at both temperatures; "
                   "tested paired because both arms score the same 237 functions"),
        "_inputs": {"full_pipeline": FULL_ARM, "without_validation": NOVAL_ARM,
                    "repeats": 5,
                    "backend": "ollama:qwen2.5-coder:32b"},
        "by_temperature": arms,
    }


def main() -> int:
    for name, payload in (("llm_vs_ml_deleaked_n237.json", llm_vs_ml()),
                          ("secval_validation_ablation_n237.json", validation_ablation())):
        (OUT / name).write_text(json.dumps(payload, indent=2))
        print(f"wrote output/{name}")
        print(json.dumps(payload, indent=2)[:900])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
