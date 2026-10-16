"""Proxy dev set scoring (rev. 2 roadmap 0.4; Fable Q2): the number every selection on the proxy uses.

A family of yes/no (noul) items is scored by balanced accuracy, the mean of the per-gold-class accuracies, so a
head that answers "yes" to everything gets 0.5 there whatever the family's yes-rate (the proxy's noul gold is about
76% "true"). Every other family is scored by accuracy. A score over several families is their item-weighted mean,
the same weights plain accuracy gives them.
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np

BINARY_TYPES = ("noul",)


def family_score(golds: list[str], correct: list[int], binary: bool) -> float:
    if not binary:
        return float(np.mean(correct))
    by_gold: dict[str, list[int]] = defaultdict(list)
    for g, c in zip(golds, correct, strict=True):
        by_gold[g].append(c)
    return float(np.mean([np.mean(v) for v in by_gold.values()]))


def proxy_score(items: list[dict], correct: dict[str, int], half: str | None = None) -> dict:
    """items: proxy items (meta.family, meta.half, type, gold); correct: item id -> 0/1. half: "A", "B" or None (both).
    Returns {"score", "n", "by_family": {family: {"score", "n", "metric"}}}."""
    fams: dict[str, list[dict]] = defaultdict(list)
    for it in items:
        if half is None or it["meta"]["half"] == half:
            fams[it["meta"]["family"]].append(it)
    by_family = {}
    for f, xs in sorted(fams.items()):
        binary = all(x["type"] in BINARY_TYPES for x in xs)
        by_family[f] = {"score": family_score([x["gold"] for x in xs], [correct[x["id"]] for x in xs], binary),
                        "n": len(xs), "metric": "balanced_accuracy" if binary else "accuracy"}
    n = sum(v["n"] for v in by_family.values())
    return {"score": float(sum(v["score"] * v["n"] for v in by_family.values()) / n) if n else float("nan"),
            "n": n, "by_family": by_family}
