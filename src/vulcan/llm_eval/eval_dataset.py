"""CVE evaluation set + prompt construction for LLM vulnerability detection.

Builds a stratified evaluation set from the LANDED Big-Vul/Devign Parquet
. Constructs zero-shot, few-shot, and chain-of-thought prompts.

Stratification: balance vulnerable/benign and spread across CWE types so the
sample isn't dominated by one bug class. Deterministic given a seed.
"""
from dataclasses import dataclass
from typing import List, Optional

import numpy as np
import pandas as pd


@dataclass
class EvalItem:
    code: str
    label: int           # 1 = vulnerable
    cwe: Optional[str] = None
    cve: Optional[str] = None
    idx: int = -1


def build_eval_set(parquet_path: str, n: int = 300, seed: int = 3407) -> List[EvalItem]:
    """Stratified n-sample eval set: ~50/50 vuln/benign, spread across CWE."""
    df = pd.read_parquet(parquet_path)
    func_col = "processed_func" if "processed_func" in df.columns else "func"
    label_col = "target"
    cwe_col = "CWE ID" if "CWE ID" in df.columns else None
    cve_col = "CVE ID" if "CVE ID" in df.columns else None

    rng = np.random.default_rng(seed)
    half = n // 2

    def sample_class(label):
        sub = df[df[label_col] == label]
        if cwe_col is not None and label == 1:
            # spread vulnerable samples across CWE groups
            groups = list(sub.groupby(cwe_col))
            rng.shuffle(groups)
            picked = []
            per = max(1, half // max(len(groups), 1))
            for _, g in groups:
                take = min(per, len(g))
                picked.append(g.sample(take, random_state=int(rng.integers(1e9))))
            out = pd.concat(picked).head(half) if picked else sub.sample(min(half, len(sub)))
        else:
            out = sub.sample(min(half, len(sub)), random_state=seed)
        return out

    pos = sample_class(1)
    neg = sample_class(0)
    chosen = pd.concat([pos, neg]).sample(frac=1.0, random_state=seed).reset_index(drop=True)

    items = []
    for i, row in chosen.iterrows():
        items.append(EvalItem(
            code=str(row[func_col]),
            label=int(row[label_col]),
            cwe=(str(row[cwe_col]) if cwe_col else None),
            cve=(str(row[cve_col]) if cve_col else None),
            idx=int(i),
        ))
    return items


def build_label_stratified_set(parquet_path: str, n_per_class: int = 150,
                               seed: int = 3407) -> List[EvalItem]:
    """Sensitivity sample: a plain label-stratified random sample
    (n_per_class vulnerable + n_per_class benign, no CWE quotas), so prevalence is
    exactly 50% and CWE composition follows the test split."""
    df = pd.read_parquet(parquet_path)
    func_col = "processed_func" if "processed_func" in df.columns else "func"
    cwe_col = "CWE ID" if "CWE ID" in df.columns else None
    cve_col = "CVE ID" if "CVE ID" in df.columns else None
    pos = df[df["target"] == 1].sample(n_per_class, random_state=seed)
    neg = df[df["target"] == 0].sample(n_per_class, random_state=seed)
    chosen = pd.concat([pos, neg]).sample(frac=1.0, random_state=seed).reset_index(drop=True)
    return [EvalItem(code=str(r[func_col]), label=int(r["target"]),
                     cwe=(str(r[cwe_col]) if cwe_col else None),
                     cve=(str(r[cve_col]) if cve_col else None), idx=int(i))
            for i, r in chosen.iterrows()]


def build_paired_set(parquet_path: str, n_pairs: int = 150,
                     seed: int = 3407) -> List[EvalItem]:
    """A random sample of PrimeVul's paired test set.

    PrimeVul's paired split stores each pair as two consecutive rows that share a
    commit_id, one vulnerable (target=1) and one fixed (target=0). ``n_pairs`` well-formed pairs are drawn at
    random (no length filter, like the Big-Vul/Devign sets) and both members are kept.
    Items are numbered 2j (first row of pair j) and 2j+1, so ``idx // 2`` is the pair id.
    """
    df = pd.read_parquet(parquet_path)
    func_col = "processed_func" if "processed_func" in df.columns else "func"
    cwe_col = "CWE ID" if "CWE ID" in df.columns else None
    pairs = []
    for k in range(0, len(df) - 1, 2):
        a, b = df.iloc[k], df.iloc[k + 1]
        if {int(a["target"]), int(b["target"])} == {0, 1} and \
                str(a.get("commit_id")) == str(b.get("commit_id")):
            pairs.append((a, b))
    if n_pairs > len(pairs):
        raise ValueError(f"asked for {n_pairs} pairs, {parquet_path} has {len(pairs)} well-formed pairs")
    rng = np.random.default_rng(seed)
    chosen = sorted(rng.choice(len(pairs), size=n_pairs, replace=False).tolist())
    items = []
    for j, p in enumerate(chosen):
        for m, r in enumerate(pairs[p]):
            items.append(EvalItem(code=str(r[func_col]), label=int(r["target"]),
                                  cwe=(str(r[cwe_col]) if cwe_col else None),
                                  cve=None, idx=2 * j + m))
    return items


# ---- prompt construction ---------------------------------------------------

_SYSTEM = ("You are a security expert performing function-level vulnerability "
           "detection. Answer about whether the given C/C++ function contains a "
           "security vulnerability.")


def zero_shot_prompt(code: str) -> str:
    return (f"Does the following function contain a security vulnerability? "
            f"Answer with exactly 'YES' or 'NO' on the first line.\n\n"
            f"```c\n{code}\n```")


def cot_prompt(code: str) -> str:
    return (f"Analyze the following function for security vulnerabilities. "
            f"Reason step by step about memory safety, input validation, and "
            f"control flow, then end with a final line 'ANSWER: YES' or "
            f"'ANSWER: NO'.\n\n```c\n{code}\n```")


def few_shot_prompt(code: str, examples: List[EvalItem]) -> str:
    shots = []
    for ex in examples:
        ans = "YES" if ex.label == 1 else "NO"
        shots.append(f"```c\n{ex.code}\n```\nVulnerable: {ans}")
    shot_block = "\n\n".join(shots)
    return (f"Here are labeled examples:\n\n{shot_block}\n\n"
            f"Now classify this function. Answer 'YES' or 'NO' on the first line.\n\n"
            f"```c\n{code}\n```")


def build_prompt(item: EvalItem, mode: str = "zero_shot",
                 shots: Optional[List[EvalItem]] = None) -> str:
    if mode == "zero_shot":
        return zero_shot_prompt(item.code)
    if mode == "cot":
        return cot_prompt(item.code)
    if mode == "few_shot":
        return few_shot_prompt(item.code, shots or [])
    raise ValueError(f"unknown prompt mode {mode!r}")


SYSTEM_PROMPT = _SYSTEM
