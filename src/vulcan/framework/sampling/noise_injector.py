"""Label-noise injection.

Integrated datasets are usually assumed to have correct labels, while prior work
shows substantial label noise. To study robustness we inject
*controlled* noise into TRAINING labels (val/test stay clean, so the measured
degradation is attributable to train-label corruption, not a corrupted test
set) and observe the performance drop.

Two regimes:
  - symmetric: flip a fraction of labels uniformly at random (an upper-bound /
    sanity baseline).
  - asymmetric structured: flip rates depend on a group key (CWE / project), so
    some vulnerability types or projects are noisier than others — closer to how
    real annotation noise is distributed.

Only training labels are touched; deterministic given a seed.
"""
from typing import Optional, Sequence

import numpy as np


def inject_symmetric(labels: Sequence[int], rate: float, seed: int = 3407) -> np.ndarray:
    """Flip ``rate`` fraction of labels uniformly at random."""
    labels = np.asarray(labels).astype(int).copy()
    if rate <= 0:
        return labels
    rng = np.random.default_rng(seed)
    n = labels.shape[0]
    flip = rng.random(n) < rate
    labels[flip] = 1 - labels[flip]
    return labels


def inject_asymmetric(
    labels: Sequence[int],
    rate: float,
    pos_to_neg: float = 1.0,
    neg_to_pos: float = 0.3,
    seed: int = 3407,
) -> np.ndarray:
    """Class-conditional flips (asymmetric noise).

    Vulnerabilities mislabeled as benign (pos->neg) are usually more common than
    the reverse, so default the reverse rate lower. Effective flip probability is
    ``rate * pos_to_neg`` for positives and ``rate * neg_to_pos`` for negatives.
    """
    labels = np.asarray(labels).astype(int).copy()
    if rate <= 0:
        return labels
    rng = np.random.default_rng(seed)
    pos = labels == 1
    neg = labels == 0
    flip_pos = pos & (rng.random(labels.shape[0]) < rate * pos_to_neg)
    flip_neg = neg & (rng.random(labels.shape[0]) < rate * neg_to_pos)
    labels[flip_pos] = 0
    labels[flip_neg] = 1
    return labels


def inject_structured(
    labels: Sequence[int],
    groups: Sequence,
    base_rate: float,
    seed: int = 3407,
    group_rate_spread: float = 0.5,
) -> np.ndarray:
    """Structured noise: per-group flip rate varies around ``base_rate``.

    Each distinct group (e.g. a CWE id or project) gets its own rate drawn in
    ``[base_rate*(1-spread), base_rate*(1+spread)]``, so noise is heterogeneous
    across vulnerability types — the realistic case. Flips are
    asymmetric within each group (positives flip more readily).
    """
    labels = np.asarray(labels).astype(int).copy()
    if base_rate <= 0:
        return labels
    groups = np.asarray(groups, dtype=object)
    rng = np.random.default_rng(seed)

    uniq = list(dict.fromkeys(groups.tolist()))
    lo, hi = base_rate * (1 - group_rate_spread), base_rate * (1 + group_rate_spread)
    group_rate = {g: float(rng.uniform(lo, hi)) for g in uniq}

    out = labels.copy()
    for g in uniq:
        idx = np.where(groups == g)[0]
        r = group_rate[g]
        sub = labels[idx]
        pos = sub == 1
        neg = sub == 0
        flip_pos = pos & (rng.random(len(idx)) < r)        # vuln -> benign
        flip_neg = neg & (rng.random(len(idx)) < r * 0.3)  # benign -> vuln (rarer)
        sub2 = sub.copy()
        sub2[flip_pos] = 0
        sub2[flip_neg] = 1
        out[idx] = sub2
    return out


def noise_report(original: Sequence[int], noisy: Sequence[int]) -> dict:
    """How many labels actually changed, by direction."""
    o = np.asarray(original).astype(int)
    n = np.asarray(noisy).astype(int)
    changed = o != n
    return {
        "n": int(o.shape[0]),
        "n_flipped": int(changed.sum()),
        "flip_rate": float(changed.mean()),
        "pos_to_neg": int(((o == 1) & (n == 0)).sum()),
        "neg_to_pos": int(((o == 0) & (n == 1)).sum()),
    }


def apply_label_noise(
    labels: Sequence[int],
    mode: str,
    rate: float,
    groups: Optional[Sequence] = None,
    seed: int = 3407,
) -> np.ndarray:
    """Dispatch: mode in {none, symmetric, asymmetric, structured}."""
    if mode in (None, "none") or rate <= 0:
        return np.asarray(labels).astype(int)
    if mode == "symmetric":
        return inject_symmetric(labels, rate, seed)
    if mode == "asymmetric":
        return inject_asymmetric(labels, rate, seed=seed)
    if mode == "structured":
        if groups is None:
            raise ValueError("structured noise needs a 'groups' sequence (CWE/project)")
        return inject_structured(labels, groups, rate, seed=seed)
    raise ValueError(f"unknown noise mode {mode!r}")
