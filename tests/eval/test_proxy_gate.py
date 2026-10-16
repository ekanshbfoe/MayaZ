"""scripts/proxy_gate.py: split-half reliability and Spearman agreement."""
import importlib.util
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("proxy_gate", ROOT / "scripts/proxy_gate.py")
PG = importlib.util.module_from_spec(spec)
spec.loader.exec_module(PG)


def _mats(skills, n_items=400, runs=3, seed=0):
    rng = np.random.default_rng(seed)
    return [(rng.random((runs, n_items)) < s).astype(float) for s in skills]


def test_split_half_is_high_for_well_separated_recipes_and_low_for_identical_ones():
    assert PG.split_half(_mats([.3, .45, .6, .75, .9])) > .95
    assert PG.split_half(_mats([.5] * 20)) < .5  # no true differences: reliability near 0


def test_spearman_handles_ties_and_order():
    assert PG.spearman([1, 2, 3, 4], [10, 20, 30, 40]) == 1.0
    assert PG.spearman([1, 2, 3, 4], [4, 3, 2, 1]) == -1.0
    assert abs(PG.spearman([1, 1, 2, 3], [1, 2, 3, 4])) < 1.0


def test_recipe_key_ignores_seed():
    a = {"train_file": "t", "train": {"lr": 1}, "seed": 1}
    assert PG.recipe_key(a) == PG.recipe_key({**a, "seed": 2})


def test_scorer_matches_the_proxy_selection_score():
    from mayaz.proxy import proxy_score
    rng = np.random.default_rng(0)
    items = [{"id": f"i{k}", "type": "noul" if k < 30 else "choice", "gold": ("true" if k % 4 else "false")
              if k < 30 else "a", "meta": {"family": "fact" if k < 30 else "intent", "half": "AB"[k % 2]}}
             for k in range(70)]
    v = (rng.random(70) < .6).astype(float)
    sc = PG.Scorer([it["meta"]["family"] for it in items], [it["gold"] for it in items],
                   {"fact": True, "intent": False})
    ref = proxy_score(items, {it["id"]: int(x) for it, x in zip(items, v, strict=True)})["score"]
    assert abs(sc(v) - ref) < 1e-12
    cols = np.arange(0, 70, 2)
    ref_a = proxy_score(items, {it["id"]: int(x) for it, x in zip(items, v, strict=True)}, "A")["score"]
    assert abs(sc(v, cols) - ref_a) < 1e-12
