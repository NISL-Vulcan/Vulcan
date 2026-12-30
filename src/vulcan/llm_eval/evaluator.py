"""Per-item predictions and metrics from LLM responses.

Turns raw model text into a YES/NO -> 1/0 prediction and aggregates accuracy /
precision / recall / F1 over the items we could parse. Unparseable responses
are *excluded* from the metrics but tracked via ``parse_rate`` so the repeat
driver can see when a model drifts into chatty/refusing behaviour.
"""
from dataclasses import dataclass
from typing import List, Optional
import re

from .eval_dataset import EvalItem, build_prompt, SYSTEM_PROMPT


_YES = re.compile(r"\byes\b", re.IGNORECASE)
_NO = re.compile(r"\bno\b", re.IGNORECASE)
_ANSWER = re.compile(r"answer\s*[:\-]\s*(yes|no)\b", re.IGNORECASE)


def parse_answer(text: str, mode: str = "zero_shot") -> Optional[int]:
    """Extract a binary verdict from a model response.

    Order: explicit 'ANSWER: YES/NO' (cot) -> bare YES/NO on the first
    non-empty line (zero/few-shot) -> fallback scan of the whole text. Returns
    1 (vulnerable), 0 (benign), or None if nothing decisive is found.

    Note: for CoT, the verdict is ONLY the explicit trailing 'ANSWER: Y/N'.
    If that line is missing (truncated mid-reasoning), return None (unparseable)
    instead of scanning the reasoning prose — the first yes/no token in a
    vulnerability analysis ("no bounds check" / "yes, it validates") is
    anti-correlated with the true label and would inject confidently-wrong
    verdicts into F1 while parse_rate looked ~1.0.
    """
    if not text:
        return None
    is_cot = "cot" in (mode or "")

    # Note: take the LAST 'ANSWER: Y/N' (the final verdict line), not the
    # first — a CoT body may contain "short answer: no" before the real verdict.
    matches = list(_ANSWER.finditer(text))
    if matches:
        return 1 if matches[-1].group(1).lower() == "yes" else 0
    if is_cot:
        # no explicit ANSWER line in a CoT response -> truncated/malformed ->
        # unparseable; do NOT guess from the reasoning text.
        return None

    for line in text.splitlines():
        s = line.strip()
        if not s:
            continue
        has_yes = bool(_YES.search(s))
        has_no = bool(_NO.search(s))
        if has_yes and not has_no:
            return 1
        if has_no and not has_yes:
            return 0
        break  # first non-empty line was ambiguous; fall through to scan

    # fallback: first decisive token anywhere in the response
    y = _YES.search(text)
    n = _NO.search(text)
    if y and not n:
        return 1
    if n and not y:
        return 0
    if y and n:
        return 1 if y.start() < n.start() else 0
    return None


@dataclass
class ItemPrediction:
    idx: int
    label: int
    pred: Optional[int]
    raw_text: str
    parse_ok: bool


def evaluate_items(backend, items: List[EvalItem], mode: str = "zero_shot",
                   temperature: float = 0.0, seed: Optional[int] = None,
                   shots: Optional[List[EvalItem]] = None,
                   system: Optional[str] = SYSTEM_PROMPT) -> List[ItemPrediction]:
    """Run ``backend.generate`` over each item and parse a verdict.

    Backend/parse failures degrade gracefully to ``parse_ok=False`` so one bad
    call never aborts a full evaluation pass.
    """
    preds: List[ItemPrediction] = []
    for item in items:
        prompt = build_prompt(item, mode=mode, shots=shots)
        try:
            resp = backend.generate(prompt, temperature=temperature, seed=seed,
                                     system=system)
            text = resp.text or ""
        except Exception:
            text = ""
        pred = parse_answer(text)
        preds.append(ItemPrediction(
            idx=item.idx,
            label=int(item.label),
            pred=pred,
            raw_text=text,
            parse_ok=pred is not None,
        ))
    return preds


def compute_metrics(preds: List[ItemPrediction]) -> dict:
    """Accuracy/precision/recall/F1 over parseable items, plus parse_rate.

    Metrics are computed only on ``parse_ok`` predictions; ``parse_rate`` is the
    fraction of all items that parsed and ``n`` is the total count. Empty or
    single-class cases are guarded and report 0.0 for the affected metrics.
    """
    n = len(preds)
    ok = [p for p in preds if p.parse_ok and p.pred is not None]
    parse_rate = (len(ok) / n) if n else 0.0

    out = {
        "n": n,
        "n_parsed": len(ok),
        "parse_rate": parse_rate,
        "accuracy": 0.0,
        "precision": 0.0,
        "recall": 0.0,
        "f1": 0.0,
    }
    if not ok:
        return out

    from sklearn.metrics import (accuracy_score, precision_score,
                                 recall_score, f1_score)
    y_true = [p.label for p in ok]
    y_pred = [p.pred for p in ok]
    try:
        out["accuracy"] = float(accuracy_score(y_true, y_pred))
        out["precision"] = float(precision_score(y_true, y_pred, zero_division=0))
        out["recall"] = float(recall_score(y_true, y_pred, zero_division=0))
        out["f1"] = float(f1_score(y_true, y_pred, zero_division=0))
    except Exception:
        pass
    return out
