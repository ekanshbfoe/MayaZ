"""Held-out evaluation (M3.6): test split + eval sets, option lists of any length, position bias, shuffle flips."""
from __future__ import annotations

from collections import defaultdict

import numpy as np

from mayaz.model.render import TextEncoder
from mayaz.model.tournament import tournament
from mayaz.train.data import make_examples
from mayaz.train.evaluate import predict


def as_item(row: dict) -> dict:
    """An eval row (gold_dist, row_id) or a built item, as an item make_examples accepts."""
    keys = [o["key"] for o in row["options"]]
    target = row.get("target") or row.get("gold_dist") or {k: float(k == row["gold"]) for k in keys}
    return {**row, "id": row.get("id", row.get("row_id")), "target": {k: float(target.get(k, 0.0)) for k in keys},
            "meta": row.get("meta", {})}


def _sub(item: dict, keys: list[str]) -> dict:
    by = {o["key"]: o for o in item["options"]}
    t = item["target"]
    return {**item, "options": [by[k] for k in keys], "gold": keys[0],
            "target": {k: (t[k] if sum(t[x] for x in keys) > 0 else 1.0) for k in keys}}


def predict_items(model, items: list[dict], device: str = "cpu", token_budget: int = 32768, fp16: bool = False,
                  direct_max: int = 64, chunk: int = 32, keep: int = 4) -> list[np.ndarray]:
    """Probabilities in each item's option order. Items over direct_max options go through the tournament."""
    tok = TextEncoder()
    out: list[np.ndarray | None] = [None] * len(items)
    small = [i for i, it in enumerate(items) if len(it["options"]) <= direct_max]
    if small:
        ex = make_examples([items[i] for i in small], tok)
        for i, p in zip(small, predict(model, ex, device, token_budget, fp16), strict=True):
            out[i] = p
    for i, it in enumerate(items):
        if out[i] is None:
            def score(keys, it=it):
                return predict(model, make_examples([_sub(it, keys)], tok), device, token_budget, fp16)[0]
            out[i] = tournament([o["key"] for o in it["options"]], score, direct_max, chunk, keep)
    return out


def position_report(items: list[dict], probs: list[np.ndarray], max_k: int = 5, min_n: int = 50) -> dict:
    """Accuracy by the gold option's index, for items with at most max_k options. spread = max - min accuracy over
    positions with at least min_n items."""
    hits: dict[int, list[bool]] = defaultdict(list)
    for it, p in zip(items, probs, strict=True):
        keys = [o["key"] for o in it["options"]]
        if len(keys) <= max_k:
            g = keys.index(it["gold"])
            hits[g].append(int(np.argmax(p)) == g)
    by = {str(g): {"n": len(h), "accuracy": float(np.mean(h))} for g, h in sorted(hits.items())}
    accs = [v["accuracy"] for v in by.values() if v["n"] >= min_n]
    return {"by_position": by, "spread": float(max(accs) - min(accs)) if len(accs) > 1 else 0.0}


def permutation_flips(model, items: list[dict], base: list[np.ndarray], seeds=(1, 2, 3), **kw) -> dict:
    """Re-score with options shuffled; flip = argmax option changes. The model is equivariant by construction, so
    flips can only come from numerics."""
    flips, n, dmax = 0, 0, 0.0
    for s in seeds:
        rng = np.random.default_rng(s)
        perms = [rng.permutation(len(it["options"])) for it in items]
        shuf = [{**it, "options": [it["options"][j] for j in pm]} for it, pm in zip(items, perms, strict=True)]
        for p0, pm, p1 in zip(base, perms, predict_items(model, shuf, **kw), strict=True):
            back = np.empty_like(p1)
            back[pm] = p1
            flips += int(np.argmax(back) != np.argmax(p0))
            dmax = max(dmax, float(np.abs(back - p0).max()))
            n += 1
    return {"n": n, "flip_rate": flips / n, "max_abs_dp": dmax}
