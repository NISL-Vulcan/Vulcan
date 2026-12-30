"""Distribution-separation metrics for vulnerable vs benign embeddings.

Replaces the legacy KL-on-t-SNE-2D code (mathematically invalid). All metrics
operate on genuine high-dimensional embeddings (see embedding_pipeline.py):

  - MMD (Maximum Mean Discrepancy) with a Gaussian kernel + median-heuristic
    bandwidth, plus a permutation test giving a p-value. This is the primary
    metric and also supplies the significance test.
  - Wasserstein-2 (sliced/average-of-1D approximation, no POT dependency).
  - Jensen-Shannon divergence on per-dimension histograms (bounded, symmetric).

MMD^2 = E[k(x,x')] + E[k(y,y')] - 2 E[k(x,y)]; ~0 means the two samples come
from the same distribution. The permutation test shuffles the pooled labels to
build a null distribution of MMD^2 and reports P(MMD^2_perm >= MMD^2_obs).
"""
from dataclasses import dataclass
from typing import Optional

import numpy as np
from scipy.spatial.distance import jensenshannon
from scipy.stats import wasserstein_distance


@dataclass
class MMDResult:
    mmd2: float            # observed MMD^2 (>= ~0)
    p_value: float         # permutation-test p-value (small => distributions differ)
    n_perm: int
    bandwidth: float       # Gaussian kernel sigma used

    def __str__(self) -> str:
        sig = "separable" if self.p_value < 0.05 else "n.s."
        return f"MMD^2={self.mmd2:.5f}, p={self.p_value:.4g} (sigma={self.bandwidth:.3f}, {sig})"


def _pairwise_sq_dists(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Squared Euclidean distances between rows of A and rows of B."""
    a2 = np.sum(A * A, axis=1)[:, None]
    b2 = np.sum(B * B, axis=1)[None, :]
    return np.maximum(a2 + b2 - 2.0 * (A @ B.T), 0.0)


def _median_heuristic(X: np.ndarray, Y: np.ndarray, rng: np.random.Generator,
                      cap: int = 500) -> float:
    """Bandwidth sigma = median pairwise distance over a pooled subsample."""
    Z = np.vstack([X, Y])
    if Z.shape[0] > cap:
        idx = rng.choice(Z.shape[0], cap, replace=False)
        Z = Z[idx]
    d2 = _pairwise_sq_dists(Z, Z)
    iu = np.triu_indices_from(d2, k=1)
    med = np.median(np.sqrt(d2[iu]))
    return float(med) if med > 0 else 1.0


def _mmd2_from_kernels(Kxx, Kyy, Kxy) -> float:
    m, n = Kxx.shape[0], Kyy.shape[0]
    # Unbiased estimator: drop the diagonal self-similarity terms.
    sum_xx = (Kxx.sum() - np.trace(Kxx)) / (m * (m - 1)) if m > 1 else 0.0
    sum_yy = (Kyy.sum() - np.trace(Kyy)) / (n * (n - 1)) if n > 1 else 0.0
    sum_xy = Kxy.mean()
    return float(sum_xx + sum_yy - 2.0 * sum_xy)


def mmd_permutation(
    X: np.ndarray,
    Y: np.ndarray,
    sigma: Optional[float] = None,
    n_perm: int = 1000,
    seed: int = 3407,
    subsample: int = 1000,
) -> MMDResult:
    """Gaussian-kernel MMD^2 with a permutation-test p-value.

    Args:
        X: (m x D) vulnerable embeddings.
        Y: (n x D) benign embeddings.
        sigma: kernel bandwidth; None => median heuristic.
        n_perm: number of label permutations for the null.
        seed: RNG seed.
        subsample: cap per class to keep the O(N^2) kernel affordable on big
            datasets (e.g. Big-Vul); sampled reproducibly.
    """
    X = np.asarray(X, dtype=np.float64)
    Y = np.asarray(Y, dtype=np.float64)
    rng = np.random.default_rng(seed)

    if X.shape[0] > subsample:
        X = X[rng.choice(X.shape[0], subsample, replace=False)]
    if Y.shape[0] > subsample:
        Y = Y[rng.choice(Y.shape[0], subsample, replace=False)]

    if sigma is None:
        sigma = _median_heuristic(X, Y, rng)
    gamma = 1.0 / (2.0 * sigma * sigma)

    Z = np.vstack([X, Y])
    m = X.shape[0]
    Kzz = np.exp(-gamma * _pairwise_sq_dists(Z, Z))

    def mmd2_for(mask_idx):
        xi = mask_idx[:m]
        yi = mask_idx[m:]
        Kxx = Kzz[np.ix_(xi, xi)]
        Kyy = Kzz[np.ix_(yi, yi)]
        Kxy = Kzz[np.ix_(xi, yi)]
        return _mmd2_from_kernels(Kxx, Kyy, Kxy)

    base = np.arange(Z.shape[0])
    observed = mmd2_for(base)

    count = 0
    for _ in range(n_perm):
        perm = rng.permutation(Z.shape[0])
        if mmd2_for(perm) >= observed:
            count += 1
    p = (count + 1) / (n_perm + 1)  # add-one smoothing, never exactly 0
    return MMDResult(mmd2=observed, p_value=float(p), n_perm=n_perm, bandwidth=float(sigma))


def wasserstein_separation(X: np.ndarray, Y: np.ndarray, seed: int = 3407,
                           n_proj: int = 50) -> float:
    """Sliced Wasserstein-1 distance between two high-dim samples.

    Average of 1-D Wasserstein distances over random projections — a standard,
    POT-free high-dimensional approximation. Larger => more separated.
    """
    X = np.asarray(X, dtype=np.float64)
    Y = np.asarray(Y, dtype=np.float64)
    rng = np.random.default_rng(seed)
    d = X.shape[1]
    total = 0.0
    for _ in range(n_proj):
        v = rng.normal(size=d)
        v /= np.linalg.norm(v) + 1e-12
        total += wasserstein_distance(X @ v, Y @ v)
    return float(total / n_proj)


def jsd_separation(X: np.ndarray, Y: np.ndarray, bins: int = 30) -> float:
    """Mean per-dimension Jensen-Shannon divergence (bounded [0,1], symmetric).

    Histograms each dimension on a shared range and averages the JSD. Bounded
    and symmetric, unlike the legacy KL, and never requires the inputs to be
    probability distributions themselves.
    """
    X = np.asarray(X, dtype=np.float64)
    Y = np.asarray(Y, dtype=np.float64)
    d = X.shape[1]
    vals = []
    for j in range(d):
        lo = min(X[:, j].min(), Y[:, j].min())
        hi = max(X[:, j].max(), Y[:, j].max())
        if hi <= lo:
            continue
        edges = np.linspace(lo, hi, bins + 1)
        px, _ = np.histogram(X[:, j], bins=edges, density=False)
        py, _ = np.histogram(Y[:, j], bins=edges, density=False)
        px = px + 1e-9
        py = py + 1e-9
        vals.append(jensenshannon(px, py, base=2))
    return float(np.mean(vals)) if vals else 0.0


def dataset_separability(X: np.ndarray, labels, seed: int = 3407,
                         n_perm: int = 1000) -> dict:
    """Convenience: all three metrics for vulnerable(1) vs benign(0)."""
    from .embedding_pipeline import split_by_label
    Xv, Xb = split_by_label(X, labels)
    if Xv.shape[0] < 2 or Xb.shape[0] < 2:
        return {"error": "need >=2 samples per class", "n_vul": int(Xv.shape[0]),
                "n_benign": int(Xb.shape[0])}
    mmd = mmd_permutation(Xv, Xb, n_perm=n_perm, seed=seed)
    return {
        "mmd2": mmd.mmd2,
        "mmd_p": mmd.p_value,
        "mmd_sigma": mmd.bandwidth,
        "wasserstein": wasserstein_separation(Xv, Xb, seed=seed),
        "jsd": jsd_separation(Xv, Xb),
        "n_vul": int(Xv.shape[0]),
        "n_benign": int(Xb.shape[0]),
    }
