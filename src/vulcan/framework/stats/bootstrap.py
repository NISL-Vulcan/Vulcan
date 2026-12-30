"""Bootstrap confidence intervals.

Used across the experiments (class ratio, leakage, reproduction, throughput,
repeated LLM runs) to attach a confidence
interval to any point estimate computed from a sample of seed-level results.

The BCa (bias-corrected and accelerated) interval is the default: it corrects
for bias and skew in the bootstrap distribution and is the standard choice when
the statistic is not a simple symmetric mean (e.g. F1, which is bounded in
[0, 1] and skews near the edges). A plain percentile interval is also provided
for sanity checks.
"""
from typing import Callable, Sequence, Tuple

import numpy as np
from scipy.stats import norm


def _resample_statistic(
    data: np.ndarray,
    statistic: Callable[[np.ndarray], float],
    n_boot: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Return the bootstrap distribution of ``statistic`` over ``data``."""
    n = data.shape[0]
    boot = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        boot[b] = statistic(data[idx])
    return boot


def bootstrap_ci(
    data: Sequence[float],
    statistic: Callable[[np.ndarray], float] = np.mean,
    confidence: float = 0.95,
    n_boot: int = 10_000,
    method: str = "bca",
    seed: int = 3407,
) -> Tuple[float, float, float]:
    """Bootstrap confidence interval for ``statistic`` of ``data``.

    Args:
        data: 1-D sample of per-seed (or per-run) measurements, e.g. F1 scores.
        statistic: function mapping a 1-D array to a scalar (default: mean).
        confidence: e.g. 0.95 for a 95% interval.
        n_boot: number of bootstrap resamples.
        method: "bca" (default) or "percentile".
        seed: RNG seed so intervals are reproducible.

    Returns:
        (point_estimate, ci_low, ci_high).
    """
    data = np.asarray(data, dtype=float)
    if data.ndim != 1:
        raise ValueError(f"data must be 1-D, got shape {data.shape}")
    if data.size == 0:
        raise ValueError("data is empty")

    point = float(statistic(data))
    alpha = 1.0 - confidence

    # A single distinct value (or single sample) has no spread to bootstrap.
    if data.size == 1 or np.ptp(data) == 0:
        return point, point, point

    rng = np.random.default_rng(seed)
    boot = _resample_statistic(data, statistic, n_boot, rng)

    if method == "percentile":
        lo = float(np.percentile(boot, 100 * alpha / 2))
        hi = float(np.percentile(boot, 100 * (1 - alpha / 2)))
        return point, lo, hi

    if method != "bca":
        raise ValueError(f"unknown method {method!r}; use 'bca' or 'percentile'")

    # --- BCa ---
    # Bias-correction factor z0: how far the point estimate sits from the
    # median of the bootstrap distribution.
    prop_less = float(np.mean(boot < point))
    if prop_less <= 0.0 or prop_less >= 1.0:
        # Degenerate bootstrap distribution; fall back to percentile.
        lo = float(np.percentile(boot, 100 * alpha / 2))
        hi = float(np.percentile(boot, 100 * (1 - alpha / 2)))
        return point, lo, hi
    z0 = norm.ppf(prop_less)

    # Acceleration via jackknife: skew of the leave-one-out estimates.
    n = data.shape[0]
    jack = np.empty(n, dtype=float)
    for i in range(n):
        jack[i] = statistic(np.delete(data, i))
    jack_mean = jack.mean()
    diff = jack_mean - jack
    denom = 6.0 * (np.sum(diff ** 2) ** 1.5)
    accel = float(np.sum(diff ** 3) / denom) if denom != 0 else 0.0

    z_alpha_lo = norm.ppf(alpha / 2)
    z_alpha_hi = norm.ppf(1 - alpha / 2)

    def _adjusted(z_a: float) -> float:
        num = z0 + z_a
        return float(norm.cdf(z0 + num / (1 - accel * num)))

    p_lo = _adjusted(z_alpha_lo)
    p_hi = _adjusted(z_alpha_hi)
    lo = float(np.percentile(boot, 100 * p_lo))
    hi = float(np.percentile(boot, 100 * p_hi))
    return point, lo, hi


def bootstrap_diff_ci(
    a: Sequence[float],
    b: Sequence[float],
    confidence: float = 0.95,
    n_boot: int = 10_000,
    seed: int = 3407,
) -> Tuple[float, float, float]:
    """BCa CI for the difference of means ``mean(a) - mean(b)``.

    Use for paired/unpaired effect sizes such as pre/post-deleakage F1 deltas
    or neg-source F1 differences. Resamples each group independently;
    for a strictly paired design feed the per-seed differences into
    :func:`bootstrap_ci` instead.
    """
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    rng = np.random.default_rng(seed)

    point = float(a.mean() - b.mean())
    boot = np.empty(n_boot, dtype=float)
    na, nb = a.shape[0], b.shape[0]
    for i in range(n_boot):
        ra = a[rng.integers(0, na, size=na)]
        rb = b[rng.integers(0, nb, size=nb)]
        boot[i] = ra.mean() - rb.mean()

    alpha = 1.0 - confidence
    lo = float(np.percentile(boot, 100 * alpha / 2))
    hi = float(np.percentile(boot, 100 * (1 - alpha / 2)))
    return point, lo, hi
