"""Acceptance check for the stats backbone — synthetic data, no GPU.

Validates three properties:
  1. A BCa CI built from a sample around a known mean COVERS that mean, and
     covers the truth at roughly the nominal rate over many synthetic draws.
  2. TOST ACCEPTS equivalence for a tight margin (delta=0.02) when two configs
     are truly close, and REJECTS equivalence for a deliberately-wrong margin
     test (delta=0.50 vs a 0.50 gap is borderline; delta=0.02 vs a 0.50 gap
     must be NOT equivalent).
  3. Wilcoxon flags a real difference and stays quiet on noise.

Run:  python -m vulcan.framework.stats._selfcheck
Exits non-zero if any check fails.
"""
import sys

import numpy as np

from . import (
    bootstrap_ci,
    tost_one_sample,
    tost_paired,
    wilcoxon_signed_rank,
)


def check_bootstrap_coverage() -> bool:
    rng = np.random.default_rng(0)
    true_mean = 0.82
    # Single representative sample: CI must contain the true mean.
    sample = rng.normal(true_mean, 0.01, size=5)
    point, lo, hi = bootstrap_ci(sample, confidence=0.95, n_boot=5000, seed=1)
    contains = lo <= true_mean <= hi
    print(f"[bootstrap] sample mean={point:.4f}, 95% CI=[{lo:.4f},{hi:.4f}], "
          f"contains {true_mean}: {contains}")

    # Coverage over many draws should be near 0.95 (loose band for n=10).
    hits = 0
    trials = 300
    for t in range(trials):
        s = rng.normal(true_mean, 0.02, size=10)
        _, l, h = bootstrap_ci(s, confidence=0.95, n_boot=1500, seed=t)
        hits += (l <= true_mean <= h)
    coverage = hits / trials
    print(f"[bootstrap] empirical 95% coverage over {trials} draws = {coverage:.3f}")
    return contains and (0.86 <= coverage <= 0.99)


def check_tost() -> bool:
    rng = np.random.default_rng(7)
    # Two configs that are genuinely close (~0.005 apart).
    a = rng.normal(0.800, 0.004, size=8)
    b = rng.normal(0.805, 0.004, size=8)

    tight = tost_paired(a, b, delta=0.02)
    print(f"[tost] close pair, delta=0.02 -> {tight}")

    # Now a large true gap of 0.50; with a tiny margin it must NOT be equivalent.
    far = tost_one_sample(rng.normal(0.50, 0.01, size=8), delta=0.02, reference=0.0)
    print(f"[tost] 0.50 gap, delta=0.02 -> {far}")

    return tight.equivalent and (not far.equivalent)


def check_wilcoxon() -> bool:
    rng = np.random.default_rng(11)
    a = rng.normal(0.80, 0.01, size=8)
    b = a - 0.05  # a real, consistent drop
    real = wilcoxon_signed_rank(a, b)
    print(f"[wilcoxon] real 0.05 drop -> {real}")

    c = rng.normal(0.80, 0.01, size=8)
    d = rng.normal(0.80, 0.01, size=8)  # pure noise, no systematic diff
    noise = wilcoxon_signed_rank(c, d)
    print(f"[wilcoxon] noise -> {noise}")
    return real.significant and (not noise.significant)


def main() -> int:
    checks = {
        "bootstrap": check_bootstrap_coverage,
        "tost": check_tost,
        "wilcoxon": check_wilcoxon,
    }
    results = {}
    for name, fn in checks.items():
        try:
            results[name] = fn()
        except Exception as exc:  # noqa: BLE001 - surface any failure as a failed check
            print(f"[{name}] ERROR: {exc}")
            results[name] = False
        print()

    ok = all(results.values())
    print("=" * 48)
    for name, passed in results.items():
        print(f"  {name:10s}: {'PASS' if passed else 'FAIL'}")
    print(f"  OVERALL   : {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
