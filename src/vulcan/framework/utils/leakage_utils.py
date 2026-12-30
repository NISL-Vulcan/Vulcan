"""Data-leakage detection primitives.

These are the building blocks for a Leakage Audit: exact duplicates, near-duplicates,
cross-split overlap, and (for time-stamped data) temporal split. A driver runs
them and reports the pre/post-deleakage performance delta; these functions just
detect and quantify.

All deterministic, CPU-only, no heavy deps (hashlib + numpy).
"""
import hashlib
import re
from typing import Dict, List, Sequence, Tuple

import numpy as np

_WS = re.compile(r"\s+")
_TOK = re.compile(r"[A-Za-z_][A-Za-z_0-9]*|\d+|[^\s\w]")


def _normalize(code: str) -> str:
    """Token-level normalize so reformatted-but-identical code hashes the same.

    Re-tokenizes and joins with single spaces, so differences that are purely
    whitespace/indentation/brace-spacing collapse to one canonical form, while
    identifier boundaries are preserved (``int x`` never becomes ``intx``).
    """
    return " ".join(_TOK.findall(str(code)))


def exact_hash(code: str) -> str:
    """SHA-256 of whitespace-normalized code."""
    return hashlib.sha256(_normalize(code).encode("utf-8", "replace")).hexdigest()


def exact_duplicates(codes: Sequence[str]) -> Dict[str, List[int]]:
    """Map hash -> list of indices, for groups with >1 member (exact dups)."""
    buckets: Dict[str, List[int]] = {}
    for i, c in enumerate(codes):
        buckets.setdefault(exact_hash(c), []).append(i)
    return {h: idxs for h, idxs in buckets.items() if len(idxs) > 1}


def _shingles(code: str, k: int = 5) -> set:
    """k-token shingles for Jaccard/MinHash near-duplicate detection."""
    toks = re.findall(r"[A-Za-z_][A-Za-z_0-9]*|[^\s\w]", _normalize(code))
    if len(toks) < k:
        return {" ".join(toks)} if toks else set()
    return {" ".join(toks[i:i + k]) for i in range(len(toks) - k + 1)}


def jaccard(a: str, b: str, k: int = 5) -> float:
    """Jaccard similarity of two code strings over k-token shingles."""
    sa, sb = _shingles(a, k), _shingles(b, k)
    if not sa and not sb:
        return 1.0
    inter = len(sa & sb)
    union = len(sa | sb)
    return inter / union if union else 0.0


def _minhash_signature(shingles: set, n_perm: int, seed: int) -> np.ndarray:
    """MinHash signature (n_perm hashes of the shingle set)."""
    rng = np.random.default_rng(seed)
    # random odd multipliers/addends for universal hashing over 64-bit space
    a = rng.integers(1, 2**61 - 1, size=n_perm) | 1
    b = rng.integers(0, 2**61 - 1, size=n_perm)
    if not shingles:
        return np.full(n_perm, np.iinfo(np.int64).max, dtype=np.int64)
    base = np.array([int(hashlib.md5(s.encode()).hexdigest()[:15], 16) for s in shingles],
                    dtype=np.int64)
    sig = np.empty(n_perm, dtype=np.int64)
    for j in range(n_perm):
        sig[j] = np.min((a[j] * base + b[j]) % (2**61 - 1))
    return sig


def near_duplicate_pairs(
    codes: Sequence[str],
    threshold: float = 0.8,
    k: int = 5,
    n_perm: int = 64,
    seed: int = 3407,
    bands: int = 16,
) -> List[Tuple[int, int, float]]:
    """Find near-duplicate index pairs via MinHash-LSH then exact Jaccard verify.

    Returns (i, j, jaccard) for pairs with Jaccard >= ``threshold``. LSH bands
    keep this from being O(n^2) on large datasets.
    """
    sigs = [_minhash_signature(_shingles(c, k), n_perm, seed) for c in codes]
    rows = n_perm // bands
    candidates = set()
    # banding: hash each band; collisions are candidate pairs
    for band in range(bands):
        buckets: Dict[bytes, List[int]] = {}
        lo, hi = band * rows, (band + 1) * rows
        for i, s in enumerate(sigs):
            key = s[lo:hi].tobytes()
            buckets.setdefault(key, []).append(i)
        for idxs in buckets.values():
            if len(idxs) > 1:
                for x in range(len(idxs)):
                    for y in range(x + 1, len(idxs)):
                        candidates.add((idxs[x], idxs[y]))

    out = []
    for i, j in candidates:
        jac = jaccard(codes[i], codes[j], k)
        if jac >= threshold:
            out.append((i, j, jac))
    return sorted(out, key=lambda t: -t[2])


def cross_split_overlap(
    train_codes: Sequence[str],
    test_codes: Sequence[str],
    mode: str = "exact",
    threshold: float = 0.8,
) -> Dict:
    """Quantify leakage from train into test.

    mode="exact": fraction of test items whose exact hash appears in train.
    mode="near" : fraction of test items with a >= threshold Jaccard match in
                  train (uses MinHash-LSH on the union for tractability).
    """
    if mode == "exact":
        train_hashes = {exact_hash(c) for c in train_codes}
        hits = [i for i, c in enumerate(test_codes) if exact_hash(c) in train_hashes]
        return {
            "mode": "exact",
            "n_test": len(test_codes),
            "n_leaked": len(hits),
            "leak_rate": len(hits) / max(len(test_codes), 1),
            "leaked_test_idx": hits,
        }
    if mode == "near":
        n_tr = len(train_codes)
        pairs = near_duplicate_pairs(list(train_codes) + list(test_codes),
                                     threshold=threshold)
        leaked_test = {j - n_tr for (i, j, _) in pairs if i < n_tr <= j}
        leaked_test |= {i - n_tr for (i, j, _) in pairs if j < n_tr <= i}
        return {
            "mode": "near",
            "threshold": threshold,
            "n_test": len(test_codes),
            "n_leaked": len(leaked_test),
            "leak_rate": len(leaked_test) / max(len(test_codes), 1),
            "leaked_test_idx": sorted(leaked_test),
        }
    raise ValueError(f"unknown mode {mode!r}; use 'exact' or 'near'")


def temporal_split_indices(
    dates: Sequence,
    train_frac: float = 0.8,
    val_frac: float = 0.1,
) -> Dict[str, np.ndarray]:
    """Chronological train/val/test split — earliest dates train, latest test.

    Prevents temporal leakage (training on samples newer than the test set).
    ``dates`` must be sortable (ISO strings or datetimes). NaN/None dates go to
    the train portion (treated as oldest) so they never leak into test.
    """
    dates = np.asarray(dates, dtype=object)
    # stable sort; push missing dates to the front (oldest)
    keys = np.array([("" if (d is None or (isinstance(d, float) and np.isnan(d)))
                      else str(d)) for d in dates])
    order = np.argsort(keys, kind="stable")
    n = len(order)
    n_tr = int(n * train_frac)
    n_val = int(n * val_frac)
    return {
        "train": order[:n_tr],
        "val": order[n_tr:n_tr + n_val],
        "test": order[n_tr + n_val:],
    }
