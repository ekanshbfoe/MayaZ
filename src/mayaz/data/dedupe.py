"""Exact and near-duplicate detection (MinHash over character 5-grams, LSH banding, union-find)."""
from __future__ import annotations

import hashlib
import re
from collections import defaultdict

import numpy as np

N_PERM, BANDS = 64, 16  # 16 bands x 4 rows: candidate pairs at Jaccard >= ~0.6, verified at the threshold
_MASK = (1 << 61) - 1
_rng = np.random.default_rng(12345)
_A = _rng.integers(1, _MASK, size=N_PERM, dtype=np.uint64)
_B = _rng.integers(0, _MASK, size=N_PERM, dtype=np.uint64)


def normalize(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip().lower()


def exact_key(state: str, question: str) -> str:
    return hashlib.sha1(f"{normalize(state)}\x1f{normalize(question)}".encode()).hexdigest()


def _shingles(s: str, n: int = 5) -> np.ndarray:
    s = normalize(s)
    grams = {s[i:i + n] for i in range(max(1, len(s) - n + 1))}
    return np.array([int.from_bytes(hashlib.blake2b(g.encode(), digest_size=8).digest(), "little") & _MASK
                     for g in grams], dtype=np.uint64)


def minhash_signature(s: str) -> np.ndarray:
    x = _shingles(s)
    with np.errstate(over="ignore"):
        h = (x[None, :] * _A[:, None] + _B[:, None]) & np.uint64(_MASK)
    return h.min(axis=1)


def cluster_near_duplicates(texts: list[str], threshold: float = 0.85) -> list[int]:
    """Return a cluster id per text; texts whose estimated Jaccard >= threshold share a cluster."""
    sigs = np.stack([minhash_signature(t) for t in texts]) if texts else np.zeros((0, N_PERM), np.uint64)
    parent = list(range(len(texts)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    r = N_PERM // BANDS
    for b in range(BANDS):
        buckets = defaultdict(list)
        for i, sig in enumerate(sigs[:, b * r:(b + 1) * r]):
            buckets[sig.tobytes()].append(i)
        for members in buckets.values():
            for n, j in enumerate(members[1:], start=1):
                for i in members[:n]:
                    if (sigs[i] == sigs[j]).mean() >= threshold:
                        a, c = find(i), find(j)
                        if a != c:
                            parent[c] = a
                        break
    return [find(i) for i in range(len(texts))]
