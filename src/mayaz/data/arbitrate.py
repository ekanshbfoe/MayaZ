"""v2 targets (V2.5): arbitrate gold G, Kev-4B p_K and the calibrated open-weight teacher p_F per row.

Rules (from the v2 research doc, section 2.4; default is prune, never flip):
- R1 consensus: argmax p_F = argmax p_K = G -> 0.8·anchor + 0.2·mean(p_F, p_K), weight 1.0
- R2 open teacher backs gold, Kev does not -> α·anchor + (1-α)·p_F, α = 0.6 + 0.3·(1 - H(p_F)/log C), weight 1.0
- R2K Kev backs gold, open teacher does not -> 0.7·anchor + 0.3·p_F, weight 1.0
- R4 probable label error: >= 2 parsed judgements and all say gold is not defensible, max p_F >= 0.8, p_K agrees
  with p_F, and Cleanlab flagged the row -> pruned (weight 0)
- R3 ambiguity (judged genuinely ambiguous, or both teachers agree against a gold that is still defensible) ->
  p_F-derived target, weight 0.7
- R5 the teachers disagree with each other and with gold -> 0.7·anchor + 0.3·p_F, weight 0.5
- R6 rows that were not relabelled -> v1 target, weight 1.0
Every kept target has gold as the argmax with margin >= MARGIN (fixes v1's under-confident disputed rows).
anchor = one-hot(G), or SORD(G) for ordinal score rows.
"""
from __future__ import annotations

import math

import numpy as np

MARGIN = 0.15
SORD_PHI = 1.0
R4_MIN_CONF = 0.8


def enforce_margin(p: np.ndarray, g: int, m: float = MARGIN) -> np.ndarray:
    """Smallest mix λ·e_g + (1-λ)·p that makes p_g exceed every other option by m."""
    others = np.delete(p, g)
    d = p[g] - (others.max() if len(others) else 0.0)
    if d >= m:
        return p
    lam = (m - d) / (1 - d)
    e = np.zeros_like(p)
    e[g] = 1.0
    return (1 - lam) * p + lam * e


def sord(n: int, g: int, phi: float = SORD_PHI) -> np.ndarray:
    q = np.exp(-phi * (np.arange(n) - g) ** 2.0)
    return q / q.sum()


def fit_temperature(pairs: list[tuple[dict[str, float], str]], grid: np.ndarray | None = None) -> float:
    """T minimising gold NLL of p^(1/T) (renormalised) over (probs, gold) pairs."""
    grid = np.exp(np.linspace(math.log(0.25), math.log(8.0), 61)) if grid is None else grid
    logs = [(np.log(np.clip(np.array(list(p.values())), 1e-12, None)), list(p).index(g)) for p, g in pairs if g in p]
    best, best_T = math.inf, 1.0
    for T in grid:
        nll = 0.0
        for lp, gi in logs:
            z = lp / T
            nll -= z[gi] - (z.max() + math.log(np.exp(z - z.max()).sum()))
        if nll < best:
            best, best_T = nll, float(T)
    return best_T


def apply_temperature(p: dict[str, float], T: float) -> dict[str, float]:
    lp = np.log(np.clip(np.array(list(p.values())), 1e-12, None)) / T
    q = np.exp(lp - lp.max())
    q /= q.sum()
    return dict(zip(p, q.tolist(), strict=True))


def restrict(p: dict[str, float], keys: list[str]) -> dict[str, float]:
    z = sum(p.get(k, 0.0) for k in keys)
    return {k: p.get(k, 0.0) / z for k in keys}


def _vec(p: dict[str, float] | None, keys: list[str]) -> np.ndarray:
    v = np.array([(p or {}).get(k, 0.0) for k in keys], float)
    return v / v.sum() if v.sum() > 0 else np.full(len(keys), 1 / len(keys))


def arbitrate(row: dict, p_f: dict[str, float] | None, p_k: dict[str, float] | None, judgements: list[dict],
              issue: bool, v1: dict[str, float] | None = None) -> dict:
    """Returns {"dist": {key: p} over the row's full option set, "weight", "rule"}."""
    keys = [o["key"] for o in row["options"]]
    g = keys.index(row["gold"])
    anchor = sord(len(keys), g) if row["type"] == "score" else np.eye(len(keys))[g]
    K = _vec(p_k, keys)

    def done(p: np.ndarray, weight: float, rule: str) -> dict:
        p = enforce_margin(p / p.sum(), g) if weight > 0 else p / p.sum()
        return {"dist": dict(zip(keys, p.tolist(), strict=True)), "weight": weight, "rule": rule}

    if p_f is None:
        return done(_vec(v1, keys) if v1 is not None else K, 1.0, "R6")
    F = _vec(p_f, keys)
    af, ak = int(F.argmax()), int(K.argmax())
    js = [j for j in judgements if j]
    indefensible = len(js) >= 2 and all(j["gold_defensible"] == "no" for j in js)
    ambiguous = any(j["ambiguity"] == "genuine" for j in js) or len({j["gold_defensible"] for j in js}) > 1
    if af == g and ak == g and not ambiguous:
        return done(0.8 * anchor + 0.2 * (F + K) / 2, 1.0, "R1")
    if indefensible and af == ak != g and F.max() >= R4_MIN_CONF and issue:
        return done(F, 0.0, "R4")
    if af == g and not ambiguous:
        h = -(F * np.log(np.clip(F, 1e-12, None))).sum() / math.log(max(2, len(keys)))
        a = 0.6 + 0.3 * (1 - h)
        return done(a * anchor + (1 - a) * F, 1.0, "R2")
    if ambiguous or af == ak:
        return done(0.5 * F + 0.5 * anchor if row["type"] == "score" else F, 0.7, "R3")
    if ak == g:
        return done(0.7 * anchor + 0.3 * F, 1.0, "R2K")
    return done(0.7 * anchor + 0.3 * F, 0.5, "R5")


def retarget_items(items: list[dict], results: dict[str, dict]) -> list[dict]:
    """v2 items keep v1's option subsets; only targets and weights change. Rows without a result keep their v1
    item unchanged; pruned rows (weight 0) are dropped."""
    from mayaz.data.items import _floor

    out = []
    for it in items:
        r = results.get(it["meta"]["row_id"])
        if r is None:
            out.append(it)
            continue
        if r["weight"] <= 0:
            continue
        keys = [o["key"] for o in it["options"]]
        p = np.array(list(restrict(r["dist"], keys).values()))
        p = enforce_margin(_floor(p), keys.index(it["gold"]))
        out.append({**it, "target": dict(zip(keys, p.tolist(), strict=True)),
                    "meta": {**it["meta"], "weight": r["weight"], "rule": r["rule"]}})
    return out
