"""Non-parametric significance tests for small seed-level samples.

With seed>=5 (GNNs >=10) the per-config sample is small and not guaranteed
normal, so paired comparisons default to the Wilcoxon signed-rank test rather
than a paired t-test. A paired t-test wrapper is also provided for when
normality is reasonable and more power is wanted.

Note the asymmetry with TOST: these tests answer "is there a DIFFERENCE";
TOST answers "is there EQUIVALENCE". Reproduction-fidelity claims need TOST;
collapse/effect claims need these.
"""
from dataclasses import dataclass
from typing import Sequence

import numpy as np
from scipy import stats


@dataclass
class TestResult:
    statistic: float
    p_value: float
    n: int
    effect: float        # median diff (Wilcoxon) or mean diff (t-test)
    test: str

    @property
    def significant(self) -> bool:
        return self.p_value < 0.05

    def __str__(self) -> str:
        sig = "significant" if self.significant else "n.s."
        return (
            f"{self.test}: stat={self.statistic:.4f}, p={self.p_value:.4g}, "
            f"n={self.n}, effect={self.effect:.4f} ({sig})"
        )


def wilcoxon_signed_rank(
    a: Sequence[float],
    b: Sequence[float],
    alternative: str = "two-sided",
) -> TestResult:
    """Paired Wilcoxon signed-rank test on matched samples ``a`` and ``b``.

    Robust default for "do these two configs differ" on small paired seed sets.
    """
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if a.shape != b.shape:
        raise ValueError(f"paired test needs equal shapes, got {a.shape} vs {b.shape}")
    diffs = a - b
    effect = float(np.median(diffs))

    # All-zero differences make the test undefined; report a null result.
    if np.all(diffs == 0):
        return TestResult(0.0, 1.0, a.shape[0], 0.0, "wilcoxon")

    try:
        stat, p = stats.wilcoxon(a, b, alternative=alternative, zero_method="wilcox")
    except ValueError:
        # scipy raises if all diffs are zero after dropping; already handled,
        # but keep a guard so a degenerate config never crashes a sweep.
        return TestResult(0.0, 1.0, a.shape[0], effect, "wilcoxon")
    return TestResult(float(stat), float(p), a.shape[0], effect, "wilcoxon")


def paired_ttest(
    a: Sequence[float],
    b: Sequence[float],
    alternative: str = "two-sided",
) -> TestResult:
    """Paired Student t-test. Use when normality is plausible and power matters."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if a.shape != b.shape:
        raise ValueError(f"paired test needs equal shapes, got {a.shape} vs {b.shape}")
    effect = float((a - b).mean())
    stat, p = stats.ttest_rel(a, b, alternative=alternative)
    return TestResult(float(stat), float(p), a.shape[0], effect, "paired-t")


def mann_whitney(
    a: Sequence[float],
    b: Sequence[float],
    alternative: str = "two-sided",
) -> TestResult:
    """Mann–Whitney U for unpaired groups (different seed sets / sizes)."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    effect = float(np.median(a) - np.median(b))
    stat, p = stats.mannwhitneyu(a, b, alternative=alternative)
    return TestResult(float(stat), float(p), a.shape[0] + b.shape[0], effect, "mann-whitney")
