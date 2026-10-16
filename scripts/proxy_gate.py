"""Gate 0.4 (replacement, 2026-10-15): recipe-level split-half reliability of the proxy dev set, and its agreement with
JevBench (reported, not gated).

Usage: python scripts/proxy_gate.py [--scores runs/proxy_scores] [--out doc/runs/gate_0.4.json]
Recipes = runs/v2*_g*/gen/generation.json candidates with an identical (train_file, train, render) config; only
recipes with >= 2 proxy-scored runs count. Reliability: 200 random item halves; per half the recipe mean (over its
seed runs) of item correctness; Pearson r between the halves' recipe means across recipes, stepped up with
Spearman-Brown 2r/(1+r) and averaged over splits. The same is computed for JevBench public 231 on the same recipes, for
comparison. Gate: proxy reliability >= 0.8. Agreement: Spearman rho of recipe proxy means vs recipe JevBench means
(V1 17M/32M/68M added as single points when scored), 95% bootstrap CI over points; it only fails the gate when the
CI lies wholly below 0. A seed-split reliability (recipe mean of one half of its seeds vs the other) is reported too.
"""
from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
V1_JEV = {f"v1-{t}": f"runs/jevbench_kaggle/jevbench/mayaz-{t}-C/results.jsonl" for t in ("17m", "32m", "68m")}
GATE = 0.8


def recipe_key(cand: dict) -> str:
    return json.dumps({"tf": cand.get("train_file"), "tr": cand.get("train", {}), "r": cand.get("render", {})},
                      sort_keys=True)


def split_half(mats: list[np.ndarray], n_split: int = 200, seed: int = 0) -> float:
    """mats: one (runs x items) 0/1 matrix per recipe, all on the same items. Mean Spearman-Brown over item halves."""
    n = mats[0].shape[1]
    rng = np.random.default_rng(seed)
    rels = []
    for _ in range(n_split):
        perm = rng.permutation(n)
        h1, h2 = perm[: n // 2], perm[n // 2:]
        a = np.array([m[:, h1].mean() for m in mats])
        b = np.array([m[:, h2].mean() for m in mats])
        r = np.corrcoef(a, b)[0, 1]
        rels.append(2 * r / (1 + r))
    return float(np.mean(rels))


def seed_split(mats: list[np.ndarray], n_split: int = 200, seed: int = 0) -> float:
    rng = np.random.default_rng(seed)
    rels = []
    for _ in range(n_split):
        a, b = [], []
        for m in mats:
            p = rng.permutation(m.shape[0])
            k = m.shape[0] // 2
            a.append(m[p[:k]].mean())
            b.append(m[p[k:]].mean())
        r = np.corrcoef(a, b)[0, 1]
        rels.append(2 * r / (1 + r))
    return float(np.mean(rels))


def _rank(x: np.ndarray) -> np.ndarray:
    o = np.argsort(x, kind="stable")
    r = np.empty(len(x))
    r[o] = np.arange(len(x))
    for v in np.unique(x):  # average ranks for ties
        r[x == v] = r[x == v].mean()
    return r


def spearman(x, y) -> float:
    return float(np.corrcoef(_rank(np.asarray(x, float)), _rank(np.asarray(y, float)))[0, 1])


def spearman_ci(x, y, n_boot: int = 5000, seed: int = 0) -> list[float]:
    x, y = np.asarray(x, float), np.asarray(y, float)
    rng = np.random.default_rng(seed)
    bs = []
    for _ in range(n_boot):
        i = rng.integers(0, len(x), len(x))
        if np.ptp(x[i]) > 0 and np.ptp(y[i]) > 0:
            bs.append(spearman(x[i], y[i]))
    return [float(np.quantile(bs, .025)), float(np.quantile(bs, .975))]


def _jev(path: Path) -> dict | None:
    if not path.exists():
        return None
    rs = {r["task_id"]: bool(r["correct"]) for r in map(json.loads, open(path))}
    return rs if len(rs) == 231 else None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores", default="runs/proxy_scores")
    ap.add_argument("--out", default="doc/runs/gate_0.4.json")
    a = ap.parse_args()
    scores = {p.stem: json.loads(p.read_text()) for p in Path(a.scores).glob("*.json")}
    recipes: dict[str, list[tuple[str, dict, dict | None]]] = {}
    for gj in sorted(glob.glob(str(ROOT / "runs/v2*_g*/gen/generation.json"))):
        run = Path(gj).parents[1]
        for g in json.load(open(gj)):
            if g["cid"] in scores:
                jev = _jev(run / f"jevbench/{g['cid']}/mayaz-17m-C/results.jsonl")
                recipes.setdefault(recipe_key(g.get("cand", {})), []).append((g["cid"], scores[g["cid"]], jev))
    multi = {k: v for k, v in recipes.items() if len(v) >= 2}
    if len(multi) < 3:
        raise SystemExit(f"only {len(multi)} recipes with >= 2 proxy-scored runs; need >= 3 for a correlation")
    items = sorted(next(iter(scores.values()))["correct"])
    pmats = [np.array([[s["correct"][i] for i in items] for _, s, _ in v], float) for v in multi.values()]
    jmulti = [v for v in multi.values() if all(j is not None for _, _, j in v)]
    jids = sorted(jmulti[0][0][2]) if jmulti else []
    jmats = [np.array([[j[i] for i in jids] for _, _, j in v], float) for v in jmulti]
    rel = split_half(pmats)
    names = [[c for c, _, _ in v] for v in multi.values()]
    px = [float(m.mean()) for m in pmats]
    jx = [float(np.mean([np.mean(list(j.values())) for _, _, j in v])) if all(j is not None for _, _, j in v)
          else None for v in multi.values()]
    pts = [(p, j, n) for p, j, n in zip(px, jx, names, strict=True) if j is not None]
    for name, jp in V1_JEV.items():
        jr = _jev(ROOT / jp)
        if name in scores and jr is not None:
            pts.append((scores[name]["accuracy"], float(np.mean(list(jr.values()))), [name]))
    rho = spearman([p for p, _, _ in pts], [j for _, j, _ in pts]) if len(pts) >= 3 else None
    ci = spearman_ci([p for p, _, _ in pts], [j for _, j, _ in pts]) if len(pts) >= 3 else None
    res = {"recipes": len(multi), "runs": sum(len(v) for v in multi.values()), "proxy_items": len(items),
           "proxy_split_half": rel, "proxy_seed_split": seed_split(pmats),
           "jevbench_split_half_same_recipes": split_half(jmats) if len(jmats) >= 3 else None,
           "jevbench_seed_split_same_recipes": seed_split(jmats) if len(jmats) >= 3 else None,
           "agreement": {"points": len(pts), "spearman": rho, "ci95": ci,
                         "detail": [{"runs": n, "proxy": p, "jevbench": j} for p, j, n in pts]},
           "gate": {"reliability": "PASS" if rel >= GATE else "FAIL", "threshold": GATE,
                    "agreement": "FAIL" if ci and ci[1] < 0 else "PASS (reported, not gated)"},
           "note": "JevBench numbers are self-run on public items, unofficial; reported only, never used to select"}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k != "agreement"} | {"agreement": {
        k: v for k, v in res["agreement"].items() if k != "detail"}}, indent=1))


if __name__ == "__main__":
    main()
