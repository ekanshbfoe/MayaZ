"""Filters for generated minimal pairs (V2.6): blind verification, leakage against protected splits, and a cap on
the generated share of each (source, label) cell. Near-duplicates inside the pool use
mayaz.data.dedupe.cluster_near_duplicates."""
from __future__ import annotations

import re
from collections import Counter, defaultdict

VERIFY_MIN_P = 0.6
LEAK_JACCARD = 0.3
LEAK_N = 5


def verified(probs: dict[str, float], intended: str, p_min: float = VERIFY_MIN_P) -> bool:
    """Blind label from a different model family must equal the intended label with p >= p_min."""
    return max(probs, key=probs.get) == intended and probs[intended] >= p_min


def _grams(s: str, n: int = LEAK_N) -> set[tuple[str, ...]]:
    w = re.findall(r"\w+", s.lower())
    return {tuple(w[i:i + n]) for i in range(max(1, len(w) - n + 1))}


def leakage_flags(texts: list[str], protected: list[str], thr: float = LEAK_JACCARD) -> list[bool]:
    """True where a text's word-5-gram Jaccard with any protected text (test, calib_holdout, eval) is >= thr."""
    pg = [_grams(p) for p in protected]
    index = defaultdict(list)
    for i, g in enumerate(pg):
        for x in g:
            index[x].append(i)
    out = []
    for t in texts:
        g = _grams(t)
        hits = Counter(i for x in g for i in index.get(x, ()))
        out.append(any(c / len(g | pg[i]) >= thr for i, c in hits.items()))
    return out


def cap_per_cell(items: list[dict], cell_counts: dict[tuple[str, str], int], frac: float = 0.25) -> list[dict]:
    """Keep generated items (in order) while they stay <= frac of each (source, gold) cell incl. themselves."""
    if not 0 < frac < 1:
        raise ValueError(f"frac must be in (0, 1), got {frac}")
    used: Counter = Counter()
    out = []
    for it in items:
        cell = (it["source"], it["gold"])
        if used[cell] + 1 <= frac / (1 - frac) * cell_counts.get(cell, 0):
            used[cell] += 1
            out.append(it)
    return out
