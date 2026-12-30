"""Distribution-separation metrics for vulnerable vs benign embeddings.

High-dimensional MMD (with permutation p-value) / sliced-Wasserstein / JSD,
replacing the legacy KL-on-2D-t-SNE code. See similarity_metric.py.
"""
from .embedding_pipeline import embed_code, embed_precomputed, split_by_label
from .similarity_metric import (
    MMDResult,
    dataset_separability,
    jsd_separation,
    mmd_permutation,
    wasserstein_separation,
)

__all__ = [
    "embed_code",
    "embed_precomputed",
    "split_by_label",
    "mmd_permutation",
    "wasserstein_separation",
    "jsd_separation",
    "dataset_separability",
    "MMDResult",
]
