"""Negative-sample source factory.

Which negatives a vulnerability dataset uses decides task difficulty and leakage. This factory tags each negative (benign) sample by its
*provenance relative to the positives* and returns a boolean eligibility mask
over ALL samples that plugs straight into ``apply_ppns(neg_mask=...)``.

Sources (NEG_SOURCES in ppns_sampler):
  - "all"           : every benign sample is eligible (default).
  - "same_commit"   : benign functions that share a commit_id with some
                      vulnerable function (the unchanged functions in a fixing
                      commit) — the hardest, most realistic negatives.
  - "cross_project" : benign functions from projects that contain NO vulnerable
                      function — easy, contamination-free negatives.
  - "post_patch"    : the patched version of a vulnerable function. Requires
                      version_before_fix/version_after_fix columns, which the
                      landed Big-Vul parquet does NOT have, so this raises a
                      clear NotSupported unless those columns are provided.

The factory never touches positives; positives always stay eligible in
apply_ppns. It only narrows the negative pool.
"""
from typing import Optional, Sequence

import numpy as np


class NegSourceNotSupported(ValueError):
    """Raised when a neg_source can't be built from the available metadata."""


def build_neg_mask(
    labels: Sequence[int],
    neg_source: str = "all",
    commit_id: Optional[Sequence] = None,
    project: Optional[Sequence] = None,
    has_post_patch: bool = False,
) -> np.ndarray:
    """Return a boolean mask (len == len(labels)) of eligible NEGATIVE samples.

    Positives are marked True too (apply_ppns ignores the mask for positives and
    only uses it to restrict the negative pool), so the mask is safe to pass
    directly as ``neg_mask``.

    Args:
        labels: 0/1 labels (1 = vulnerable).
        neg_source: one of "all" / "same_commit" / "cross_project" / "post_patch".
        commit_id: per-sample commit identifier (needed for same_commit).
        project:   per-sample project name (needed for cross_project).
        has_post_patch: whether post-patch columns are available.
    """
    labels = np.asarray(labels).astype(int)
    n = labels.shape[0]
    pos = labels == 1
    neg = labels == 0
    mask = np.ones(n, dtype=bool)  # positives stay True throughout

    if neg_source == "all":
        return mask

    if neg_source == "same_commit":
        if commit_id is None:
            raise NegSourceNotSupported("same_commit needs a commit_id column")
        commit_id = np.asarray(commit_id, dtype=object)
        vuln_commits = set(commit_id[pos].tolist())
        # eligible negatives: benign whose commit also produced a vulnerability
        elig_neg = neg & np.array([c in vuln_commits for c in commit_id])
        mask = pos | elig_neg
        if elig_neg.sum() == 0:
            raise NegSourceNotSupported(
                "no benign sample shares a commit with a vulnerability")
        return mask

    if neg_source == "cross_project":
        if project is None:
            raise NegSourceNotSupported("cross_project needs a project column")
        project = np.asarray(project, dtype=object)
        vuln_projects = set(project[pos].tolist())
        # eligible negatives: benign from projects with NO vulnerability
        elig_neg = neg & np.array([p not in vuln_projects for p in project])
        mask = pos | elig_neg
        if elig_neg.sum() == 0:
            raise NegSourceNotSupported(
                "every project containing benigns also contains a vulnerability; "
                "cross_project pool is empty")
        return mask

    if neg_source == "post_patch":
        if not has_post_patch:
            raise NegSourceNotSupported(
                "post_patch needs version_before_fix/version_after_fix columns, "
                "absent in the landed Big-Vul/Devign parquet")
        # When available, post-patch negatives are tagged upstream; the dataset
        # passes a precomputed mask. We do not fabricate them here.
        raise NegSourceNotSupported("post_patch mask must be supplied by the loader")

    raise NegSourceNotSupported(f"unknown neg_source {neg_source!r}")


def neg_source_feasible(neg_source: str, columns: Sequence[str]) -> bool:
    """Quick feasibility check for a dataset given its available columns."""
    cols = set(columns)
    if neg_source == "all":
        return True
    if neg_source == "same_commit":
        return "commit_id" in cols
    if neg_source == "cross_project":
        return "project" in cols
    if neg_source == "post_patch":
        return {"version_before_fix", "version_after_fix"} <= cols
    return False
