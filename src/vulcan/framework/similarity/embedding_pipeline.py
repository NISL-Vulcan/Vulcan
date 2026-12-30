"""Code -> high-dimensional embedding pipeline for similarity metrics.

The legacy similarity code computed metrics on 2-D t-SNE coordinates fed to
scipy.stats.entropy as if they were probability distributions — mathematically
invalid. This pipeline produces genuine high-dimensional vectors (token TF-IDF
+ optional PCA) on which MMD / Wasserstein / JSD are well defined.

Deterministic (fixed seed), CPU-only, no gensim/Word2Vec training dependency.
For a stronger embedding the same interface accepts pre-computed vectors via
``embed_precomputed`` (e.g. CodeBERT CLS vectors) without changing the metrics.
"""
from typing import List, Optional, Sequence

import numpy as np
from sklearn.decomposition import PCA
from sklearn.feature_extraction.text import TfidfVectorizer

# A light code tokenizer: split on non-identifier chars but keep operators as
# tokens, so structure (->, ==, etc.) survives. Good enough as a deterministic
# bag-of-subtokens; the metrics care about distributional separation, not parse.
_TOKEN_PATTERN = r"[A-Za-z_][A-Za-z_0-9]*|[+\-*/%=<>!&|^~]+|[{}()\[\];,.]"


def embed_code(
    code: Sequence[str],
    dim: int = 256,
    pca_dim: Optional[int] = 64,
    seed: int = 3407,
    ngram: int = 1,
) -> np.ndarray:
    """Embed a list of code strings into an (N x D) high-dim matrix.

    TF-IDF over code (sub)tokens, then optional PCA to ``pca_dim``. Returns a
    dense float matrix; rows align with ``code``.

    Args:
        code: function source strings.
        dim: max TF-IDF vocabulary size (the raw high-dim space).
        pca_dim: if set and < effective rank, reduce to this many components.
            None keeps the full TF-IDF space.
        seed: PCA randomized-solver seed (reproducible).
        ngram: token n-gram upper bound (1 = unigrams).
    """
    code = [str(c) if c is not None else "" for c in code]
    vec = TfidfVectorizer(
        token_pattern=_TOKEN_PATTERN,
        max_features=dim,
        ngram_range=(1, ngram),
        lowercase=False,
    )
    try:
        X = vec.fit_transform(code).toarray().astype(np.float64)
    except ValueError:
        # Degenerate corpus (all-empty / no tokens, e.g. a method that returned
        # only empty outputs). Return a zero matrix so downstream metrics treat
        # the two sets as indistinguishable rather than crashing.
        return np.zeros((len(code), 1), dtype=np.float64)

    if pca_dim is not None and X.shape[1] > pca_dim and X.shape[0] > pca_dim:
        n_comp = min(pca_dim, X.shape[0] - 1, X.shape[1])
        X = PCA(n_components=n_comp, random_state=seed).fit_transform(X)
    return X


def embed_precomputed(vectors: Sequence[Sequence[float]],
                      pca_dim: Optional[int] = None,
                      seed: int = 3407) -> np.ndarray:
    """Pass-through for externally computed embeddings (e.g. CodeBERT CLS).

    Optionally PCA-reduces them so all datasets share one comparable space.
    """
    X = np.asarray(vectors, dtype=np.float64)
    if X.ndim != 2:
        raise ValueError(f"expected 2-D vectors, got shape {X.shape}")
    if pca_dim is not None and X.shape[1] > pca_dim and X.shape[0] > pca_dim:
        n_comp = min(pca_dim, X.shape[0] - 1, X.shape[1])
        X = PCA(n_components=n_comp, random_state=seed).fit_transform(X)
    return X


def split_by_label(X: np.ndarray, labels: Sequence[int]):
    """Split an embedding matrix into (vulnerable, benign) sub-matrices."""
    labels = np.asarray(labels).astype(int)
    return X[labels == 1], X[labels == 0]
