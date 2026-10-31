"""Gate 0.4 (replacement, 2026-10-15): recipe-level split-half reliability of the proxy dev set, and its agreement with
JevBench (reported, not gated).

Usage: python scripts/proxy_gate.py [--scores runs/proxy_scores] [--proxy data/proxy_dev] [--out doc/runs/gate_0.4.json]
           [--prefix proxy_dev] [--candidates 'research/v2-32m/generations/g32-*.json']
proxy-dev-32 (32M roadmap D1): --proxy data/mayaz_v2_32m --prefix proxy_dev_32 --candidates as above; the 32M
generation files (candidate lists, no local generation.json) add their runs, keyed with tier 32m so a 32M recipe never
pools with a 17M one; JevBench results are read from the run's own tier folder (mayaz-<tier>-C).
Recipes = runs/v2*_g*/gen/generation.json candidates with an identical (train_file, train, render) config; only
recipes with >= 2 proxy-scored runs count. Scores are the proxy selection score (mayaz.proxy: yes/no families by
balanced accuracy, Fable Q2) of the recipe's mean item correctness over its seed runs. Reliability: 200 random item
halves; Pearson r between the halves' recipe scores across recipes, averaged over splits and stepped up with Spearman-
Brown 2r/(1+r) (the first report averaged per-split Spearman-Brown values; also reported); a mean r <= 0 means no
recipe signal, reported as such. Gate: proxy reliability >= 0.8. Status is PROVISIONAL (engineer decision 2026-10-16,
Fable Q3) until re-verified on the recipes of Gen A. Also reported (Fable Q3): the fixed A/B halves, a 95% CI from
resampling recipes, the leave-one-recipe-out range, per-family reliabilities, a seed-split reliability (one half of
each recipe's seeds vs the other), the same item-split on JevBench public 231 for the same recipes, and agreement:
Spearman rho of recipe proxy scores vs recipe JevBench means (V1 17M/32M/68M added as single points when scored), 95%
bootstrap CI; agreement only fails the gate when its CI lies wholly below 0.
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


def recipe_key(cand: dict, tier: str | None = None) -> str:
    key = {"tf": cand.get("train_file"), "tr": cand.get("train", {}), "r": cand.get("render", {})}
    if tier:
        key["tier"] = tier
    return json.dumps(key, sort_keys=True)


class Scorer:
    """Proxy selection score of an item-correctness vector over a column subset (mayaz.proxy rule, vectorised):
    per family accuracy, or balanced accuracy (mean over gold classes) for yes/no families, item-weighted."""

    def __init__(self, fams: list[str] | None = None, golds: list[str] | None = None,
                 binary: dict[str, bool] | None = None, n: int | None = None):
        n = n if fams is None else len(fams)
        self.groups = [np.arange(n)] if fams is None else []
        self.binary_groups = []
        if fams is not None:
            for f in sorted(set(fams)):
                idx = np.array([i for i, x in enumerate(fams) if x == f])
                if binary and binary.get(f):
                    classes = sorted({golds[i] for i in idx})
                    self.binary_groups.append([idx[[golds[i] == g for i in idx]] for g in classes])
                else:
                    self.groups.append(idx)

    def __call__(self, v: np.ndarray, cols: np.ndarray | None = None) -> float:
        mask = np.zeros(len(v), bool)
        mask[np.arange(len(v)) if cols is None else cols] = True
        tot = num = 0.0
        for idx in self.groups:
            sel = idx[mask[idx]]
            if len(sel):
                num += v[sel].sum()
                tot += len(sel)
        for classes in self.binary_groups:
            sels = [c[mask[c]] for c in classes]
            k = sum(len(x) for x in sels)
            if k:
                num += k * np.mean([v[x].mean() for x in sels if len(x)])
                tot += k
        return num / tot


def _sb(a, b) -> float:
    r = np.corrcoef(a, b)[0, 1]
    return 2 * r / (1 + r)


def half_scores(mats: list[np.ndarray], score: Scorer, cols: np.ndarray | None = None, n_split: int = 200,
                seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """(n_split x recipes) scores of the two random item halves (drawn within cols)."""
    cols = np.arange(mats[0].shape[1]) if cols is None else cols
    rng = np.random.default_rng(seed)
    vs = [m.mean(0) for m in mats]
    a, b = np.zeros((n_split, len(mats))), np.zeros((n_split, len(mats)))
    for s in range(n_split):
        perm = rng.permutation(cols)
        h1, h2 = perm[: len(cols) // 2], perm[len(cols) // 2:]
        a[s] = [score(v, h1) for v in vs]
        b[s] = [score(v, h2) for v in vs]
    return a, b


def mean_sb(a: np.ndarray, b: np.ndarray, rows: np.ndarray | None = None, per_split: bool = False) -> float:
    """Spearman-Brown of the mean half-half correlation over splits (stable when a split's r is near -1). per_split:
    the mean of per-split Spearman-Brown values instead (the convention of the first Gate 0.4 report)."""
    rows = np.arange(a.shape[1]) if rows is None else rows
    rs = [np.corrcoef(x[rows], y[rows])[0, 1] for x, y in zip(a, b, strict=True)]
    if per_split:
        return float(np.mean([2 * r / (1 + r) for r in rs]))
    r = float(np.mean(rs))
    return 2 * r / (1 + r)


def split_half(mats: list[np.ndarray], n_split: int = 200, seed: int = 0, score: Scorer | None = None,
               cols: np.ndarray | None = None) -> float:
    """mats: one (runs x items) 0/1 matrix per recipe, all on the same items. Mean Spearman-Brown over item halves."""
    score = score or Scorer(n=mats[0].shape[1])
    return mean_sb(*half_scores(mats, score, cols, n_split, seed))


def seed_split(mats: list[np.ndarray], n_split: int = 200, seed: int = 0, score: Scorer | None = None) -> float:
    score = score or Scorer(n=mats[0].shape[1])
    rng = np.random.default_rng(seed)
    rels = []
    for _ in range(n_split):
        a, b = [], []
        for m in mats:
            p = rng.permutation(m.shape[0])
            k = m.shape[0] // 2
            a.append(score(m[p[:k]].mean(0)))
            b.append(score(m[p[k:]].mean(0)))
        rels.append(_sb(a, b))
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
    ap.add_argument("--proxy", default="data/proxy_dev")
    ap.add_argument("--out", default=None, help="default doc/runs/gate_0.4.json (proxy_dev) or gate_0.4_32m.json")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--prefix", default="proxy_dev")
    ap.add_argument("--candidates", default="", help="glob of 32M generation candidate files (tier 32m)")
    a = ap.parse_args()
    rows = [it for h in ("A", "B") for it in map(json.loads, open(Path(a.proxy) / f"{a.prefix}_{h}.jsonl"))]
    meta = {it["id"]: it for it in rows}
    if len(meta) != len(rows):  # correctness is keyed by id: repeated ids would merge items silently
        raise SystemExit(f"{a.proxy}: {len(rows) - len(meta)} repeated item ids")
    scores = {p.stem: json.loads(p.read_text()) for p in Path(a.scores).glob("*.json")
              if p.name != "merge.json"}  # merge_proxy_shards.py bookkeeping, not a score file
    for name, s in scores.items():
        if set(s["correct"]) != set(meta):
            raise SystemExit(f"{name}: scored items differ from {a.proxy} (stale scores?)")
    recipes: dict[str, list[tuple[str, dict, dict | None]]] = {}
    for gj in sorted(glob.glob(str(ROOT / "runs/v2*_g*/gen/generation.json"))):
        run = Path(gj).parents[1]
        for g in json.load(open(gj)):
            if g["cid"] in scores:
                jev = _jev(run / f"jevbench/{g['cid']}/mayaz-17m-C/results.jsonl")
                recipes.setdefault(recipe_key(g.get("cand", {})), []).append((g["cid"], scores[g["cid"]], jev))
    for cf in sorted(glob.glob(str(ROOT / a.candidates))) if a.candidates else []:
        if cf.endswith(".amend.json"):
            continue
        for c in json.load(open(cf)):
            if c["cid"] in scores:
                jevs = glob.glob(str(ROOT / f"runs/v2gen_*/jevbench/{c['cid']}/mayaz-32m-C/results.jsonl"))
                jev = _jev(Path(jevs[0])) if jevs else None
                recipes.setdefault(recipe_key(c, "32m"), []).append((c["cid"], scores[c["cid"]], jev))
    multi = {k: v for k, v in recipes.items() if len(v) >= 2}
    if len(multi) < 3:
        raise SystemExit(f"only {len(multi)} recipes with >= 2 proxy-scored runs; need >= 3 for a correlation")
    items = sorted(meta)
    fams = [meta[i]["meta"]["family"] for i in items]
    binary = {f: all(meta[i]["type"] == "noul" for i in items if meta[i]["meta"]["family"] == f) for f in set(fams)}
    score = Scorer(fams, [meta[i]["gold"] for i in items], binary)
    pmats = [np.array([[s["correct"][i] for i in items] for _, s, _ in v], float) for v in multi.values()]
    jmulti = [v for v in multi.values() if all(j is not None for _, _, j in v)]
    jids = sorted(jmulti[0][0][2]) if jmulti else []
    jmats = [np.array([[j[i] for i in jids] for _, _, j in v], float) for v in jmulti]
    ha, hb = half_scores(pmats, score)
    rel = mean_sb(ha, hb)
    rng = np.random.default_rng(1)
    boots = []
    for _ in range(a.n_boot):  # resample recipes; skip draws with fewer than 3 distinct recipes
        rows = rng.integers(0, len(pmats), len(pmats))
        if len(set(rows)) >= 3:
            boots.append(mean_sb(ha, hb, rows))
    loo = [mean_sb(ha, hb, np.array([j for j in range(len(pmats)) if j != i])) for i in range(len(pmats))]
    col_a = np.array([k for k, i in enumerate(items) if meta[i]["meta"]["half"] == "A"])
    col_b = np.array([k for k, i in enumerate(items) if meta[i]["meta"]["half"] == "B"])
    vs = [m.mean(0) for m in pmats]
    fixed = _sb([score(v, col_a) for v in vs], [score(v, col_b) for v in vs])
    per_family = {}
    for f in sorted(set(fams)):
        cols = np.array([k for k, x in enumerate(fams) if x == f])
        fa, fb = half_scores(pmats, score, cols)
        r = float(np.mean([np.corrcoef(x, y)[0, 1] for x, y in zip(fa, fb, strict=True)]))
        per_family[f] = {"n": len(cols), "metric": "balanced_accuracy" if binary[f] else "accuracy", "mean_r": r,
                         "split_half": 2 * r / (1 + r) if r > 0 else None}
    names = [[c for c, _, _ in v] for v in multi.values()]
    px = [float(score(v)) for v in vs]
    jx = [float(np.mean([np.mean(list(j.values())) for _, _, j in v])) if all(j is not None for _, _, j in v)
          else None for v in multi.values()]
    pts = [(p, j, n) for p, j, n in zip(px, jx, names, strict=True) if j is not None]
    v2_only = len(pts)
    for name, jp in V1_JEV.items():
        jr = _jev(ROOT / jp)
        if name in scores and jr is not None:
            v = np.array([scores[name]["correct"][i] for i in items], float)
            pts.append((float(score(v)), float(np.mean(list(jr.values()))), [name]))
    rho = spearman([p for p, _, _ in pts], [j for _, j, _ in pts]) if len(pts) >= 3 else None
    ci = spearman_ci([p for p, _, _ in pts], [j for _, j, _ in pts]) if len(pts) >= 3 else None
    rho_v2 = spearman([p for p, _, _ in pts[:v2_only]], [j for _, j, _ in pts[:v2_only]]) if v2_only >= 3 else None
    from mayaz.proxy import SELECTION_FAMILIES
    sel_cols = np.array([k for k, x in enumerate(fams) if x in SELECTION_FAMILIES])
    sa, sb = half_scores(pmats, score, sel_cols)
    rel_sel = mean_sb(sa, sb)
    sel_boots = []
    for _ in range(a.n_boot):
        rows = rng.integers(0, len(pmats), len(pmats))
        if len(set(rows)) >= 3:
            sel_boots.append(mean_sb(sa, sb, rows))
    sel_a = np.array([k for k in col_a if fams[k] in SELECTION_FAMILIES])
    sel_b = np.array([k for k in col_b if fams[k] in SELECTION_FAMILIES])
    selection = {"families": list(SELECTION_FAMILIES), "items": len(sel_cols), "split_half": rel_sel,
                 "ci95_recipe_bootstrap": [float(np.quantile(sel_boots, .025)), float(np.quantile(sel_boots, .975))],
                 "leave_one_recipe_out": [float(min(x)), float(max(x))] if (x := [
                     mean_sb(sa, sb, np.array([j for j in range(len(pmats)) if j != i])) for i in range(len(pmats))])
                 else None,
                 "fixed_halves_AB": float(_sb([score(v, sel_a) for v in vs], [score(v, sel_b) for v in vs])),
                 "seed_split": seed_split([m[:, sel_cols] for m in pmats], score=Scorer(
                     [fams[k] for k in sel_cols], [meta[items[k]]["gold"] for k in sel_cols], binary))}
    passed = rel_sel >= GATE
    res = {"recipes": len(multi), "runs": sum(len(v) for v in multi.values()), "proxy_items": len(items),
           "score": "mayaz.proxy selection score (yes/no families balanced)",
           "selection_score": selection,
           "proxy_split_half": rel, "proxy_split_half_mean_of_splits": mean_sb(ha, hb, per_split=True),
           "proxy_split_half_ci95_recipe_bootstrap": [float(np.quantile(boots, .025)), float(np.quantile(boots, .975))],
           "proxy_split_half_leave_one_recipe_out": [float(min(loo)), float(max(loo))],
           "proxy_fixed_halves_AB": float(fixed),
           "proxy_split_half_by_family": per_family,
           "proxy_seed_split": seed_split(pmats, score=score),
           "jevbench_split_half_same_recipes": split_half(jmats) if len(jmats) >= 3 else None,
           "jevbench_seed_split_same_recipes": seed_split(jmats) if len(jmats) >= 3 else None,
           "agreement": {"points": len(pts), "spearman": rho, "ci95": ci, "spearman_v2_recipes_only": rho_v2,
                         "detail": [{"runs": n, "proxy": p, "jevbench": j} for p, j, n in pts]},
           "gate": {"reliability": ("PROVISIONAL PASS" if passed else "FAIL"), "threshold": GATE,
                    "on": "selection score (Gate 0.4 option 1, engineer decision 2026-10-16)",
                    "provisional": "re-verify on Gen A recipes (engineer decision 2026-10-16, Fable Q3)",
                    "agreement": "FAIL" if ci and ci[1] < 0 else "PASS (reported, not gated)"},
           "note": "JevBench numbers are self-run on public items, unofficial; reported only, never used to select"}
    a.out = a.out or ("doc/runs/gate_0.4.json" if a.prefix == "proxy_dev" else "doc/runs/gate_0.4_32m.json")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k != "agreement"} | {"agreement": {
        k: v for k, v in res["agreement"].items() if k != "detail"}}, indent=1))


if __name__ == "__main__":
    main()
