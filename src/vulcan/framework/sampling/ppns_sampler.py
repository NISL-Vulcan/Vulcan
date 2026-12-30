"""Unified PPNS sampler — controls the training class ratio.

PPNS = Proportion of Positive aNd negative Samples, expressed as the target
ratio  positive : negative.

  - ppns = 1.0  -> balanced (one positive per negative)            [old PPNS=1]
  - ppns < 1.0  -> slide toward real-world imbalance (positives rare)
  - ppns = None -> keep the dataset's native ratio (no resampling)

Sliding ppns from 1.0 down toward the dataset's natural ratio is exactly the
class-ratio sweep: it makes the balanced→realistic transition a
continuous, controllable axis instead of the old binary balanced/raw toggle.

This consolidates the three scattered, inconsistent implementations:
  - config_templates.py:576  make_it_imbalanced / imbalanced_ratio flag
  - vddata.py:113             undersample-only, formerly unseeded
  - dckm_binary.py:111        _make_ndss18_imbalanced (vul:non_vul = ratio:1)

It operates purely on label indices, so it is independent of how each loader
stores samples (DataFrame, ndarray, tensor): you get back the indices to keep,
then index your own storage. Always seeded -> reproducible splits.
"""
from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np

# Negative-sample source levels. The sampler itself only selects which
# *indices* count as the negative pool; the dataset is responsible for tagging
# each negative with its source so these masks can be applied.
NEG_SOURCES = ("all", "same_commit", "post_patch", "cross_project")


@dataclass
class PPNSResult:
    keep_idx: np.ndarray          # indices to keep (into the original array)
    n_pos: int
    n_neg: int
    ppns: Optional[float]         # achieved positive:negative ratio
    method: str                   # "downsample" | "upsample" | "none"

    @property
    def ratio(self) -> float:
        return self.n_pos / max(self.n_neg, 1)


def apply_ppns(
    labels: Sequence[int],
    ppns: Optional[float] = 1.0,
    mode: str = "downsample",
    seed: int = 3407,
    neg_mask: Optional[Sequence[bool]] = None,
) -> PPNSResult:
    """Return indices realizing a target positive:negative ratio ``ppns``.

    Args:
        labels: 1-D 0/1 labels (1 = vulnerable/positive).
        ppns: target positive:negative ratio. 1.0 = balanced; <1 = toward
            imbalance; >1 = positive-majority; None = keep native ratio.
        mode: how to reach the ratio:
            "downsample" — remove from the majority side (default; matches the
                legacy behavior and avoids fabricating samples).
            "upsample"   — duplicate the minority side (use with care; can
                inflate metrics, report it explicitly).
        seed: RNG seed (reproducible).
        neg_mask: optional boolean mask over ``labels`` selecting which negatives
            are eligible (negative-source restriction). Positives are never
            masked. ``True`` = eligible.

    Returns:
        PPNSResult with the kept indices and the achieved ratio.
    """
    labels = np.asarray(labels).astype(int)
    n = labels.shape[0]
    rng = np.random.default_rng(seed)

    pos_idx = np.where(labels == 1)[0]
    neg_idx = np.where(labels == 0)[0]

    if neg_mask is not None:
        neg_mask = np.asarray(neg_mask, dtype=bool)
        if neg_mask.shape[0] != n:
            raise ValueError(f"neg_mask length {neg_mask.shape[0]} != labels length {n}")
        neg_idx = neg_idx[neg_mask[neg_idx]]

    # Degenerate cases: nothing to balance.
    if ppns is None or len(pos_idx) == 0 or len(neg_idx) == 0:
        keep = np.concatenate([pos_idx, neg_idx])
        rng.shuffle(keep)
        return PPNSResult(keep, len(pos_idx), len(neg_idx),
                          (len(pos_idx) / max(len(neg_idx), 1)) if neg_idx.size else None,
                          "none")
    if ppns <= 0:
        raise ValueError("ppns must be > 0 or None")

    n_pos, n_neg = len(pos_idx), len(neg_idx)
    cur_ratio = n_pos / n_neg

    if mode == "downsample":
        if cur_ratio > ppns:
            # too many positives -> drop positives
            target_pos = max(1, int(round(ppns * n_neg)))
            keep_pos = rng.choice(pos_idx, size=min(target_pos, n_pos), replace=False)
            keep_neg = neg_idx
        else:
            # too many negatives -> drop negatives
            target_neg = max(1, int(round(n_pos / ppns)))
            keep_neg = rng.choice(neg_idx, size=min(target_neg, n_neg), replace=False)
            keep_pos = pos_idx
        keep = np.concatenate([keep_pos, keep_neg])
        method = "downsample"

    elif mode == "upsample":
        if cur_ratio < ppns:
            # need more positives -> duplicate positives
            target_pos = int(round(ppns * n_neg))
            extra = rng.choice(pos_idx, size=max(0, target_pos - n_pos), replace=True)
            keep = np.concatenate([pos_idx, extra, neg_idx])
        else:
            target_neg = int(round(n_pos / ppns))
            extra = rng.choice(neg_idx, size=max(0, target_neg - n_neg), replace=True)
            keep = np.concatenate([pos_idx, neg_idx, extra])
        method = "upsample"
    else:
        raise ValueError(f"unknown mode {mode!r}; use 'downsample' or 'upsample'")

    rng.shuffle(keep)
    kept_labels = labels[keep]
    return PPNSResult(
        keep_idx=keep.astype(np.int64),
        n_pos=int((kept_labels == 1).sum()),
        n_neg=int((kept_labels == 0).sum()),
        ppns=ppns,
        method=method,
    )


def ppns_sweep_points(
    natural_ratio: float,
    n_points: int = 5,
    include_balanced: bool = True,
) -> list:
    """Suggest a log-spaced PPNS sweep from balanced (1.0) toward the natural ratio.

    Used by the ratio-sweep driver to pick the imbalance points. Returns a
    descending list, e.g. natural_ratio=0.03, n_points=5 ->
    [1.0, 0.46, 0.21, 0.066, 0.03], so the sweep ends at the dataset's real
    imbalance rather than an arbitrary floor.
    """
    if natural_ratio <= 0 or natural_ratio >= 1:
        # Fall back to a generic decade sweep if the natural ratio is unusable.
        base = [1.0, 0.5, 0.2, 0.1, 0.05]
        return base[:n_points]
    hi, lo = 1.0, natural_ratio
    pts = np.geomspace(hi, lo, n_points)
    out = sorted({round(float(p), 4) for p in pts}, reverse=True)
    if include_balanced and 1.0 not in out:
        out = [1.0] + out
    return out
