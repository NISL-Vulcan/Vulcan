"""Statistical backbone for the Vulcan experiments.

Every experimental unit reports through this module:
  - bootstrap_ci / bootstrap_diff_ci : BCa confidence intervals for any
    seed-level point estimate (F1, IPS, similarity).
  - tost_paired / tost_one_sample / tost_independent : equivalence testing
    with a PRE-REGISTERED margin (faithful reproduction).
  - wilcoxon_signed_rank / paired_ttest / mann_whitney : difference testing
    (collapse / effect significance).

Difference vs equivalence is deliberate: use Wilcoxon/t for "is there an
effect" (collapse curve), use TOST for "is it equivalent" (reproduction).
A non-significant difference is NOT equivalence.
"""
from .bootstrap import bootstrap_ci, bootstrap_diff_ci
from .tost import TOSTResult, tost_independent, tost_one_sample, tost_paired
from .wilcoxon import (
    TestResult,
    mann_whitney,
    paired_ttest,
    wilcoxon_signed_rank,
)

__all__ = [
    "bootstrap_ci",
    "bootstrap_diff_ci",
    "tost_paired",
    "tost_one_sample",
    "tost_independent",
    "TOSTResult",
    "wilcoxon_signed_rank",
    "paired_ttest",
    "mann_whitney",
    "TestResult",
]
