"""Reproducibility driver — applies the protocol to ANY AgenticVDMethod.

This driver programs against the AgenticVDMethod abstraction, never against a
specific agent. So any method (native LLM, JitVul ReAct, SecVulEval pipeline, a
future agent) that satisfies the contract automatically gets the full
distributional-reproducibility measurement: N repeats x temperature sweep ->
prediction stability + metric CI + cross-run distribution distance, plus the
optional variability observables (tool-call counts, trace lengths) when the
method exposes them.

That uniformity IS the contribution: one protocol, many heterogeneous methods.
"""
import json
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from typing import Callable, List, Optional

import numpy as np

from .method import AgenticVDMethod, RunContext
from .evaluator import compute_metrics, ItemPrediction
from .repro_metrics import protocol_report


def _outcomes_to_preds(outcomes, items) -> List[ItemPrediction]:
    return [ItemPrediction(idx=it.idx, label=int(it.label), pred=o.verdict,
                           raw_text=o.raw_text, parse_ok=o.verdict is not None)
            for o, it in zip(outcomes, items)]


def _yes_rate(verdicts):
    """Fraction of parsed verdicts that are 1 (vulnerable) for one item across a
    group of repeats. None (unparseable) votes are ignored; an all-None item
    yields 0.5 (maximally uncertain) so it can't masquerade as a stable signal."""
    valid = [v for v in verdicts if v is not None]
    if not valid:
        return 0.5
    return sum(1 for v in valid if int(v) == 1) / len(valid)


# API-backed methods are I/O-bound: predicting each item is an independent
# network round-trip, so a pool of threads gives a near-linear speedup without
# touching the GPU. Overridable via LLM_REPRO_WORKERS (1 = the old serial path,
# which the agent adapters with their own concurrency may still prefer).
_MAX_WORKERS = int(os.environ.get("LLM_REPRO_WORKERS", "12"))


SEED_MODES = ("shared", "per_item")


def item_seed(repeat_seed: int, idx: int) -> int:
    """Request seed for one item in one repeat under seed_mode='per_item'.

    A hash of (repeat seed, item index), so every (repeat, item) request gets its
    own sampler state while the run stays exactly reproducible. Plain arithmetic
    such as repeat_seed + idx would make item i of repeat r share a seed with item
    i+1 of repeat r-1.
    """
    import hashlib
    h = hashlib.sha256(f"vulcan-item-seed:{int(repeat_seed)}:{int(idx)}".encode()).digest()
    return int.from_bytes(h[:4], "big") & 0x7FFFFFFF


def run_once(method: AgenticVDMethod, items, ctx: RunContext, max_workers: Optional[int] = None,
             seed_mode: str = "shared"):
    """One full pass over the eval set; returns (outcomes, metrics).

    Items are predicted concurrently (thread pool) since each ``method.predict``
    is an independent API round-trip. Order is preserved so downstream
    per-item alignment is unchanged.

    ``seed_mode='shared'`` (default) sends ``ctx.seed`` with
    every item of the pass. Backends that reseed their sampler per request (Ollama /
    llama.cpp) then draw the same random number for the first token of every item,
    so the items' sampling noise is perfectly correlated within a repeat.
    ``seed_mode='per_item'`` sends ``item_seed(ctx.seed, idx)`` instead, giving each
    request an independent draw; the seed used is recorded in ``outcome.meta``.
    """
    if seed_mode not in SEED_MODES:
        raise ValueError(f"seed_mode must be one of {SEED_MODES}, got {seed_mode!r}")
    if seed_mode == "per_item" and ctx.seed is None:
        raise ValueError("seed_mode='per_item' needs a repeat seed in ctx.seed")

    def _predict(it):
        if seed_mode == "shared":
            return method.predict(it.code, ctx)
        s = item_seed(ctx.seed, it.idx)
        o = method.predict(it.code, replace(ctx, seed=s))
        o.meta = dict(o.meta or {})
        o.meta["item_seed"] = s
        return o

    workers = max_workers if max_workers is not None else _MAX_WORKERS
    if workers <= 1:
        outcomes = [_predict(it) for it in items]
    else:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            outcomes = list(ex.map(_predict, items))
    metrics = compute_metrics(_outcomes_to_preds(outcomes, items))
    return outcomes, metrics


def _variability_observables(all_outcomes) -> dict:
    """Aggregate optional observables across all repeats (when exposed)."""
    tool_calls = [o.tool_calls for run in all_outcomes for o in run
                  if o.tool_calls is not None]
    turns = [o.n_turns for run in all_outcomes for o in run if o.n_turns is not None]
    trace_lens = [len(o.trace) for run in all_outcomes for o in run
                  if o.trace is not None]
    out = {}
    if tool_calls:
        out["tool_calls"] = {"mean": float(np.mean(tool_calls)),
                             "std": float(np.std(tool_calls)),
                             "n": len(tool_calls)}
    if turns:
        out["n_turns"] = {"mean": float(np.mean(turns)), "std": float(np.std(turns))}
    if trace_lens:
        out["trace_len"] = {"mean": float(np.mean(trace_lens)),
                            "std": float(np.std(trace_lens))}
    return out


def _append_transcript(path, method, prompt_variant, temp, repeat, outcomes, items):
    """Append one jsonl line per item for this (temp, repeat) pass.

    Persists the raw model/agent output alongside the item's ground truth
    (label + CWE) so a downstream hallucination-proxy pass can check whether the
    CWE-IDs and API names the model asserts in free text actually exist. Only
    fires when a transcript_path is given, so default runs are unaffected.
    """
    with open(path, "a") as f:
        for o, it in zip(outcomes, items):
            rec = {
                "method": method.name,
                "prompt_variant": prompt_variant,
                "temp": temp,
                "repeat": repeat,
                "idx": int(it.idx),
                "label": int(it.label),
                "cwe": it.cwe,
                "verdict": o.verdict,
                "n_turns": o.n_turns,
                "tool_calls": o.tool_calls,
                "raw_text": o.raw_text,
            }
            err = (o.meta or {}).get("error")
            if err:  # failed backend call (only written when present, so the format is unchanged otherwise)
                rec["error"] = err
            s = (o.meta or {}).get("item_seed")
            if s is not None:  # seed_mode='per_item' only
                rec["seed"] = s
            f.write(json.dumps(rec) + "\n")


def run_reproducibility(
    method: AgenticVDMethod,
    items,
    temperatures: List[float],
    n_repeats: int = 10,
    base_seed: int = 3407,
    prompt_variant: Optional[str] = None,
    progress: Optional[Callable[[dict], None]] = None,
    transcript_path: Optional[str] = None,
    seed_mode: str = "shared",
) -> dict:
    """Full protocol for one method across a temperature sweep.

    For each temperature: run the eval set ``n_repeats`` times, then compute the
    3-layer reproducibility report (stability over repeats, F1-distribution CI,
    and MMD distance between the first two repeats' output distributions). Also
    aggregates whatever optional variability observables the method exposes.

    ``progress`` (if given) is called after every repeat with a small dict
    (method/temp/repeat/f1), so a long unbuffered run is monitorable without
    waiting for the whole method to finish.

    ``transcript_path`` (if given) appends every item's raw output + ground truth
    as jsonl, feeding the hallucination-proxy analysis. Off by default.

    ``seed_mode``: repeat r always uses base seed ``base_seed + r``. 'shared' sends
    it with every item ; 'per_item' derives one seed per
    (repeat, item) from it, see ``run_once``.
    """
    n_items = len(items)
    per_temp = {}

    for temp in temperatures:
        repeat_outcomes = []   # [repeat][item] -> AgentOutcome
        per_repeat_f1 = []
        for r in range(n_repeats):
            ctx = RunContext(temperature=temp, seed=base_seed + r,
                             prompt_variant=prompt_variant)
            outcomes, metrics = run_once(method, items, ctx, seed_mode=seed_mode)
            repeat_outcomes.append(outcomes)
            per_repeat_f1.append(metrics["f1"])
            if transcript_path is not None:
                _append_transcript(transcript_path, method, prompt_variant,
                                   temp, r + 1, outcomes, items)
            if progress is not None:
                n_parsed = sum(1 for o in outcomes if o.verdict is not None)
                progress({"method": method.name, "temp": temp, "repeat": r + 1,
                          "n_repeats": n_repeats, "f1": round(float(metrics["f1"]), 4),
                          "parsed": n_parsed, "n_items": n_items})

        # per_item_runs[i] = predictions for item i across repeats
        per_item_runs = [[repeat_outcomes[r][i].verdict for r in range(n_repeats)]
                         for i in range(n_items)]
        # Note: layer-3 distribution distance now runs on the PREDICTION
        # distribution (per-item YES-rate), not raw response text (which measured
        # verbosity/style, over-flagging CoT-vs-terse and blind to prediction
        # flips). And we POOL the repeats into two halves instead of comparing
        # only repeat[0] vs repeat[1] (which self-compared at n_repeats==1 and
        # wasted 8/10 repeats at the default N).
        half = max(1, n_repeats // 2)
        groupA = list(range(half))
        groupB = list(range(half, n_repeats)) or [half - 1]
        runA_rates = [_yes_rate([repeat_outcomes[r][i].verdict for r in groupA])
                      for i in range(n_items)]
        runB_rates = [_yes_rate([repeat_outcomes[r][i].verdict for r in groupB])
                      for i in range(n_items)]

        report = protocol_report(per_item_runs, per_repeat_f1, runA_rates, runB_rates,
                                 n_repeats=n_repeats)
        report["variability"] = _variability_observables(repeat_outcomes)
        report["temperature"] = temp
        report["n_repeats"] = n_repeats
        per_temp[str(temp)] = report

    out = {
        "method": method.name,
        "agentness": method.agentness,
        "capabilities": method.capabilities(),
        "n_items": n_items,
        "by_temperature": per_temp,
    }
    if seed_mode != "shared":  # key only present for the non-default protocol
        out["seed_mode"] = seed_mode
    return out


def save_report(report: dict, path: str):
    with open(path, "w") as f:
        json.dump(report, f, indent=2)
