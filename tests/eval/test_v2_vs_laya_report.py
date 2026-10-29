"""V2-vs-Laya report statistics (scripts/v2_vs_laya_report.py)."""
import importlib.util
import math
from pathlib import Path

import numpy as np
import pytest

spec = importlib.util.spec_from_file_location(
    "v2_vs_laya_report", Path(__file__).resolve().parents[2] / "scripts" / "v2_vs_laya_report.py")
R = importlib.util.module_from_spec(spec)
spec.loader.exec_module(R)


def _it(i, gold="a", t="choice", group=None):
    return {"id": f"x/{i}", "type": t, "gold": gold, "group": group or f"g{i}",
            "options": [{"key": "a"}, {"key": "b"}, {"key": "c"}]}


def test_mcnemar_exact_matches_the_binomial():
    a = [1] * 10 + [0] * 2 + [1] * 5
    b = [0] * 10 + [1] * 2 + [1] * 5
    r = R.mcnemar_exact(a, b)
    want = 2 * sum(math.comb(12, i) for i in range(3)) / 2 ** 12
    assert r["a_only"] == 10 and r["b_only"] == 2 and r["p"] == pytest.approx(want)
    assert R.mcnemar_exact([1, 0], [1, 0])["p"] == 1.0


def test_errors_never_count_as_correct():
    it = _it(0)
    assert R.correct(it, {"choice": "a"}) == 1
    assert R.correct(it, {"choice": None, "error": "x"}) == 0
    assert R.correct(it, {"choice": "a", "error": "x"}) == 0


def test_balanced_accuracy_weights_each_gold_class_equally():
    items = [_it(i, "true" if i < 8 else "false", "noul") for i in range(10)]
    c = [1] * 8 + [0, 1]
    assert R.balanced_accuracy(items, c) == pytest.approx((1.0 + 0.5) / 2)


def test_bootstrap_ci_contains_the_delta_and_resamples_groups():
    items = [_it(i, group=f"g{i // 2}") for i in range(200)]
    rng = np.random.default_rng(1)
    ca = list(rng.integers(0, 2, 200))
    cb = [1] * 200
    lo, hi = R.group_bootstrap_delta(items, ca, cb)
    d = 1 - np.mean(ca)
    assert lo <= d <= hi and hi - lo < 0.3


def test_missing_or_duplicate_predictions_fail(tmp_path):
    with pytest.raises(ValueError):
        R.complete([_it(0), _it(1)], {"x/0": {}}, "s", "m")
    (tmp_path / "a.jsonl").write_text('{"id": "x/0"}\n')
    (tmp_path / "b.jsonl").write_text('{"id": "x/0"}\n')
    with pytest.raises(ValueError):
        R.load_preds(str(tmp_path))


def test_refit_tempers_an_overconfident_model_toward_its_accuracy():
    rng = np.random.default_rng(0)
    dev, preds = [], {}
    for i in range(300):
        it = _it(i, gold="abc"[rng.integers(3)])
        pick = it["gold"] if rng.random() < 0.6 else "abc"[(("abc".index(it["gold"])) + 1) % 3]
        preds[it["id"]] = {"probs": {k: (0.98 if k == pick else 0.01) for k in "abc"}, "choice": pick}
        dev.append(it)
    temps = R.refit(dev, preds)
    shipped, refit = R.calibration(dev, preds), R.calibration(dev, preds, temps)
    assert temps["global"] > 1.0 and refit["ece"] < shipped["ece"] and refit["nll"] < shipped["nll"]


def test_equal_ids_in_different_sets_stay_apart():
    p = {("gate1/paws", "paws/1"): {"choice": "a"}, ("diagnose/paws", "paws/1"): {"choice": "b"},
         ("calib_dev", "x/0"): {"choice": "a"}}
    assert R.subset(p, "gate1") == {"paws/1": {"choice": "a"}}
    assert R.subset(p, "diagnose/paws") == {"paws/1": {"choice": "b"}}
    assert R.subset(p, "calib_dev") == {"x/0": {"choice": "a"}}
    assert R.subset(p, "diagnose/pa") == {}


def test_override_rows_replace_never_add(tmp_path, monkeypatch):
    base, fix = tmp_path / "base", tmp_path / "fix"
    base.mkdir()
    fix.mkdir()
    (base / "a.jsonl").write_text('{"id": "x/0", "set": "s", "choice": "a"}\n{"id": "x/1", "set": "s", "choice": "a"}\n')
    (fix / "b.jsonl").write_text('{"id": "x/1", "set": "s", "choice": "b"}\n')
    p = R.load_preds(str(base))
    p.update(R.load_preds(str(fix)))
    assert R.subset(p, "s")["x/1"]["choice"] == "b" and len(R.subset(p, "s")) == 2
