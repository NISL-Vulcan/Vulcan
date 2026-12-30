"""Shared train-split resampling hook for dataset loaders.

LineVul wired PPNS + neg_source + label-noise inline; to avoid copying that into
every loader (regvd, devign_partial, dckm, trvd ...), this helper does it once.
A loader calls ``apply_train_sampling(labels, args, ...)`` on the TRAIN split and
gets back the indices to keep + the (possibly noised) labels.

Only the training split should call this — val/test keep their natural
distribution and clean labels so metrics reflect a realistic test set.
"""
from typing import Optional, Sequence, Tuple

import numpy as np


def apply_train_sampling(
    labels: Sequence[int],
    args,
    commit_id: Optional[Sequence] = None,
    project: Optional[Sequence] = None,
    tag: str = "loader",
) -> Tuple[np.ndarray, np.ndarray]:
    """Apply PPNS + neg_source + label-noise to a training split.

    Args:
        labels: 0/1 labels for the train split.
        args: a namespace/dict-like with optional attrs ppns, neg_source,
            ppns_mode, noise_mode, noise_rate, seed.
        commit_id / project: per-sample metadata for neg_source.
        tag: short name for log lines.

    Returns:
        (keep_idx, kept_labels) — indices into the original train arrays, and the
        labels after optional noise injection. If no ppns is set, returns all
        indices unchanged.
    """
    def _get(name, default=None):
        if hasattr(args, name):
            return getattr(args, name)
        if isinstance(args, dict):
            return args.get(name, default)
        return default

    labels = np.asarray(labels).astype(int)
    n = labels.shape[0]
    seed = int(_get("seed", 3407) or 3407)

    ppns = _get("ppns", None)
    if ppns is None:
        return np.arange(n), labels

    from vulcan.framework.sampling import apply_ppns, build_neg_mask, NegSourceNotSupported

    # Restrict negative pool by provenance.
    neg_source = _get("neg_source", "all")
    neg_mask = None
    if neg_source and neg_source != "all":
        try:
            neg_mask = build_neg_mask(labels.tolist(), neg_source,
                                      commit_id=list(commit_id) if commit_id is not None else None,
                                      project=list(project) if project is not None else None)
            print(f"[{tag}] neg_source={neg_source} -> "
                  f"{int((neg_mask & (labels == 0)).sum())} eligible negatives")
        except NegSourceNotSupported as e:
            print(f"[{tag}] neg_source={neg_source} not usable ({e}); using all negatives")

    res = apply_ppns(labels.tolist(), ppns=float(ppns),
                     mode=_get("ppns_mode", "downsample"), seed=seed, neg_mask=neg_mask)
    keep_idx = res.keep_idx
    print(f"[{tag}] PPNS={ppns} -> train pos={res.n_pos} neg={res.n_neg} "
          f"(ratio={res.ratio:.4f}, {res.method})")

    kept_labels = labels[keep_idx]

    # Optional label noise on the (resampled) train labels.
    noise_mode = _get("noise_mode", None)
    noise_rate = float(_get("noise_rate", 0.0) or 0.0)
    if noise_mode and noise_mode != "none" and noise_rate > 0:
        from vulcan.framework.sampling.noise_injector import apply_label_noise, noise_report
        kept_labels_noisy = apply_label_noise(kept_labels.tolist(), noise_mode,
                                              noise_rate, seed=seed)
        rep = noise_report(kept_labels.tolist(), kept_labels_noisy)
        print(f"[{tag}] noise={noise_mode}@{noise_rate} -> flipped {rep['n_flipped']} "
              f"({rep['flip_rate']:.3f})")
        kept_labels = np.asarray(kept_labels_noisy)

    return keep_idx, kept_labels
