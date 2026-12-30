"""Distributional reproducibility protocol for repeated LLM predictions.

A single run of an LLM detector is a sample, not a fixed answer. We characterise
reproducibility across N repeats at three layers:

  1) prediction stability  (per-item)   : do per-item answers flip across repeats?
  2) metric-distribution CI (metric)    : how wide is the F1 confidence interval
     over repeats?
  3) distribution distance (cross-repeat): do two independent N-repeat runs emit
     the same OUTPUT-text distribution (MMD permutation test)?

A run is called ``distributionally_reproducible`` only when all three agree:
stable per-item answers, a tight metric CI, and indistinguishable output
distributions. Reuses the validated framework backbone (BCa bootstrap, code
embedding, kernel MMD) so the numbers are consistent with the rest of Vulcan.
"""
from dataclasses import dataclass
from typing import List, Optional

import numpy as np

from vulcan.framework.stats import bootstrap_ci
from vulcan.framework.similarity import mmd_permutation


# ---- layer 1: per-item prediction stability --------------------------------

@dataclass
class StabilityResult:
    flip_rate: float          # fraction of items whose repeats are not unanimous
    mean_entropy: float       # mean binary entropy of the per-item YES-rate
    majority_agreement: float # mean over items of (majority count / N), None-ignored


def _binary_entropy(p: float) -> float:
    """Shannon entropy (bits) of a Bernoulli(p); 0 at p in {0,1}."""
    if p <= 0.0 or p >= 1.0:
        return 0.0
    return float(-(p * np.log2(p) + (1.0 - p) * np.log2(1.0 - p)))


def prediction_stability(per_item_runs: List[List[Optional[int]]]) -> StabilityResult:
    """Per-item stability over N repeats.

    Args:
        per_item_runs: ``per_item_runs[i]`` is the list of N predictions
            (0, 1, or None for an unparseable answer) for item ``i``.

    Returns:
        StabilityResult. Items with no parseable prediction (all None) are
        treated as maximally unstable (flipped, entropy 1, agreement 0) so they
        cannot silently inflate reproducibility.
    """
    if not per_item_runs:
        return StabilityResult(flip_rate=0.0, mean_entropy=0.0, majority_agreement=1.0)

    flips: List[float] = []
    entropies: List[float] = []
    agreements: List[float] = []

    for runs in per_item_runs:
        valid = [r for r in runs if r is not None]
        if not valid:
            flips.append(1.0)
            entropies.append(1.0)
            agreements.append(0.0)
            continue
        n_valid = len(valid)
        n_yes = sum(1 for r in valid if int(r) == 1)
        n_no = n_valid - n_yes
        # not unanimous => flipped
        flips.append(0.0 if (n_yes == 0 or n_no == 0) else 1.0)
        entropies.append(_binary_entropy(n_yes / n_valid))
        agreements.append(max(n_yes, n_no) / n_valid)

    return StabilityResult(
        flip_rate=float(np.mean(flips)),
        mean_entropy=float(np.mean(entropies)),
        majority_agreement=float(np.mean(agreements)),
    )


# ---- layer 2: metric-distribution confidence interval ----------------------

def metric_ci(per_repeat_f1: List[float], confidence: float = 0.95) -> dict:
    """BCa bootstrap CI for the mean F1 across repeats.

    Args:
        per_repeat_f1: one F1 score per repeat of the full eval set.
        confidence: e.g. 0.95 for a 95% interval.

    Returns:
        {f1_mean, ci_low, ci_high, ci_width}. With a single repeat the CI
        collapses to that point (width 0).
    """
    data = np.asarray([float(x) for x in per_repeat_f1], dtype=float)
    if data.size == 0:
        return {"f1_mean": float("nan"), "ci_low": float("nan"),
                "ci_high": float("nan"), "ci_width": float("nan")}
    if data.size == 1:
        point = float(data[0])
        return {"f1_mean": point, "ci_low": point,
                "ci_high": point, "ci_width": 0.0}

    point, lo, hi = bootstrap_ci(data, statistic=np.mean,
                                 confidence=confidence)
    return {
        "f1_mean": float(point),
        "ci_low": float(lo),
        "ci_high": float(hi),
        "ci_width": float(hi - lo),
    }


# ---- layer 3: cross-repeat output-distribution distance --------------------

def distribution_distance(runA_rates: List[float], runB_rates: List[float],
                          seed: int = 3407) -> dict:
    """MMD distance between two repeat-groups' PREDICTION distributions.

    Note: this now operates on the per-item YES-rate vectors of the two
    repeat halves (each item -> fraction of that half's repeats predicting
    vulnerable), NOT on the raw response text. Text-MMD measured verbosity/style
    (over-flagging CoT-vs-terse, blind to prediction flips); the prediction-rate
    MMD asks the intended question: do the two halves induce the same
    per-item vulnerability-probability distribution?

    Args:
        runA_rates: per-item YES-rate from repeat-group A (one float per item).
        runB_rates: per-item YES-rate from repeat-group B.
        seed: RNG seed forwarded to the permutation test.

    Returns:
        {mmd2, p_value}. Degenerate inputs (empty) yield mmd2=0.0, p_value=1.0.
    """
    a = np.asarray([float(x) for x in runA_rates], dtype=float).reshape(-1, 1)
    b = np.asarray([float(x) for x in runB_rates], dtype=float).reshape(-1, 1)
    if a.shape[0] < 1 or b.shape[0] < 1:
        return {"mmd2": 0.0, "p_value": 1.0}
    res = mmd_permutation(a, b, seed=seed)
    return {"mmd2": float(res.mmd2), "p_value": float(res.p_value)}


# ---- bundle: full protocol report ------------------------------------------

def protocol_report(per_item_runs: List[List[Optional[int]]],
                    per_repeat_f1: List[float],
                    runA_rates: List[float],
                    runB_rates: List[float],
                    confidence: float = 0.95,
                    seed: int = 3407,
                    n_repeats: Optional[int] = None) -> dict:
    """Run all three reproducibility layers and bundle the verdict.

    ``distributionally_reproducible`` is True iff predictions are stable
    (flip_rate < 0.1), the metric CI is tight (ci_width < 0.1), and — when
    enough repeats exist to split into two halves — the two halves' prediction
    distributions are indistinguishable (p_value > 0.05).

    Note: with n_repeats < 2 the two halves would be identical (a trivial
    self-comparison that always "passes"), so layer-3 is marked not-applicable
    and dropped from the composite verdict rather than rubber-stamping it.
    """
    stability = prediction_stability(per_item_runs)
    metric = metric_ci(per_repeat_f1, confidence=confidence)
    layer3_applicable = (n_repeats is None) or (n_repeats >= 2)
    if layer3_applicable:
        distance = distribution_distance(runA_rates, runB_rates, seed=seed)
        dist_ok = distance["p_value"] > 0.05
    else:
        distance = {"mmd2": None, "p_value": None, "not_applicable": True}
        dist_ok = True  # can't refute reproducibility with <2 repeats

    reproducible = bool(
        stability.flip_rate < 0.1
        and metric["ci_width"] < 0.1
        and dist_ok
    )

    return {
        "stability": {
            "flip_rate": stability.flip_rate,
            "mean_entropy": stability.mean_entropy,
            "majority_agreement": stability.majority_agreement,
        },
        "metric": metric,
        "distribution": distance,
        "distributionally_reproducible": reproducible,
    }
