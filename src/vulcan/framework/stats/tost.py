"""TOST — Two One-Sided Tests for statistical equivalence.

Is a small reproduction deviation measurement noise or a real difference? A non-significant t-test
does NOT establish equivalence (absence of evidence != evidence of absence).
TOST does: it tests whether the difference falls *inside* a pre-registered
equivalence margin [-delta, +delta]. We reject non-equivalence only if BOTH
one-sided tests reject, i.e. the (1-2*alpha) CI of the difference lies entirely
within the margin.

IMPORTANT: ``delta`` (the equivalence margin) must be chosen BEFORE looking at
the data and recorded in the paper. Picking delta to make a result "pass" is
p-hacking. Pass it explicitly; there is deliberately no default.
"""
from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np
from scipy import stats


@dataclass
class TOSTResult:
    mean_diff: float          # observed difference of means (a - b, or a - reference)
    delta: float              # equivalence margin (symmetric: [-delta, +delta])
    p_lower: float            # p-value of H0: diff <= -delta
    p_upper: float            # p-value of H0: diff >= +delta
    p_value: float            # overall TOST p = max(p_lower, p_upper)
    equivalent: bool          # True iff p_value < alpha (equivalence established)
    ci_low: float             # (1-2*alpha) CI of the difference
    ci_high: float
    alpha: float

    def __str__(self) -> str:
        verdict = "EQUIVALENT" if self.equivalent else "NOT equivalent"
        return (
            f"TOST: diff={self.mean_diff:.4f}, margin=±{self.delta:.4f}, "
            f"{(1 - 2 * self.alpha) * 100:.0f}% CI=[{self.ci_low:.4f}, {self.ci_high:.4f}], "
            f"p={self.p_value:.4g} -> {verdict}"
        )


def tost_paired(
    a: Sequence[float],
    b: Sequence[float],
    delta: float,
    alpha: float = 0.05,
) -> TOSTResult:
    """Paired TOST: are ``a`` and ``b`` equivalent within ±``delta``?

    Use when each seed produces a matched pair (e.g. original-impl F1 vs
    Vulcan-impl F1 at the same seed). Operates on the per-seed differences.
    """
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if a.shape != b.shape:
        raise ValueError(f"paired TOST needs equal shapes, got {a.shape} vs {b.shape}")
    return tost_one_sample(a - b, delta=delta, alpha=alpha, _label="paired-diff")


def tost_one_sample(
    diffs: Sequence[float],
    delta: float,
    reference: float = 0.0,
    alpha: float = 0.05,
    _label: str = "one-sample",
) -> TOSTResult:
    """One-sample TOST: is ``mean(diffs)`` equivalent to ``reference`` within ±delta?

    Use for "reproduced value vs a single published number": feed the
    per-seed reproduced scores as ``diffs`` and the published score as
    ``reference``.
    """
    if delta <= 0:
        raise ValueError("delta (equivalence margin) must be > 0 and pre-registered")
    x = np.asarray(diffs, dtype=float) - reference
    n = x.shape[0]
    if n < 2:
        raise ValueError("need >= 2 observations for TOST")

    mean = float(x.mean())
    sd = float(x.std(ddof=1))
    se = sd / np.sqrt(n)
    df = n - 1

    if se == 0:
        # Zero variance: equivalence is decided purely by whether the point is
        # inside the margin.
        equivalent = abs(mean) < delta
        p = 0.0 if equivalent else 1.0
        return TOSTResult(mean, delta, p, p, p, equivalent, mean, mean, alpha)

    # H0_lower: diff <= -delta  -> one-sided upper t-test
    t_lower = (mean + delta) / se
    p_lower = float(stats.t.sf(t_lower, df))
    # H0_upper: diff >= +delta  -> one-sided lower t-test
    t_upper = (mean - delta) / se
    p_upper = float(stats.t.cdf(t_upper, df))

    p_value = max(p_lower, p_upper)
    equivalent = p_value < alpha

    # (1 - 2*alpha) CI is the interval whose containment in [-delta, delta]
    # is equivalent to the TOST decision.
    t_crit = stats.t.ppf(1 - alpha, df)
    ci_low = mean - t_crit * se
    ci_high = mean + t_crit * se

    return TOSTResult(
        mean_diff=mean,
        delta=delta,
        p_lower=p_lower,
        p_upper=p_upper,
        p_value=p_value,
        equivalent=equivalent,
        ci_low=float(ci_low),
        ci_high=float(ci_high),
        alpha=alpha,
    )


def tost_independent(
    a: Sequence[float],
    b: Sequence[float],
    delta: float,
    alpha: float = 0.05,
    equal_var: bool = False,
) -> TOSTResult:
    """Independent-samples TOST (Welch by default).

    Use when ``a`` and ``b`` are unpaired groups (e.g. neg-source A runs vs
    neg-source B runs with different seed sets).
    """
    if delta <= 0:
        raise ValueError("delta (equivalence margin) must be > 0 and pre-registered")
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    na, nb = a.shape[0], b.shape[0]
    if na < 2 or nb < 2:
        raise ValueError("need >= 2 observations per group")

    mean = float(a.mean() - b.mean())
    va, vb = a.var(ddof=1), b.var(ddof=1)
    se = float(np.sqrt(va / na + vb / nb))

    if equal_var:
        df: float = na + nb - 2
        sp2 = ((na - 1) * va + (nb - 1) * vb) / df
        se = float(np.sqrt(sp2 * (1.0 / na + 1.0 / nb)))
    else:
        # Welch–Satterthwaite degrees of freedom.
        df = (va / na + vb / nb) ** 2 / (
            (va / na) ** 2 / (na - 1) + (vb / nb) ** 2 / (nb - 1)
        )

    if se == 0:
        equivalent = abs(mean) < delta
        p = 0.0 if equivalent else 1.0
        return TOSTResult(mean, delta, p, p, p, equivalent, mean, mean, alpha)

    p_lower = float(stats.t.sf((mean + delta) / se, df))
    p_upper = float(stats.t.cdf((mean - delta) / se, df))
    p_value = max(p_lower, p_upper)
    equivalent = p_value < alpha

    t_crit = stats.t.ppf(1 - alpha, df)
    return TOSTResult(
        mean_diff=mean,
        delta=delta,
        p_lower=p_lower,
        p_upper=p_upper,
        p_value=p_value,
        equivalent=equivalent,
        ci_low=float(mean - t_crit * se),
        ci_high=float(mean + t_crit * se),
        alpha=alpha,
    )
