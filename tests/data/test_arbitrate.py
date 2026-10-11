"""V2.5: arbitration of gold G, Kev-4B p_K and the calibrated open teacher p_F into v2 row targets."""
import numpy as np
import pytest

from mayaz.data.arbitrate import (
    MARGIN,
    apply_temperature,
    arbitrate,
    enforce_margin,
    fit_temperature,
    restrict,
    sord,
)

KEYS = ["a", "b", "c", "d"]


def _row(gold="a", type_="choice"):
    return {"row_id": "s/train/1", "source": "s", "type": type_, "gold": gold, "options": [{"key": k} for k in KEYS]}


def J(defensible="yes", ambiguity="none", issue="none"):
    return {"gold_defensible": defensible, "ambiguity": ambiguity, "gold_issue": issue, "decision_rule": ""}


def _check(out, gold="a"):
    p = np.array([out["dist"][k] for k in KEYS])
    assert abs(p.sum() - 1) < 1e-9
    if out["weight"] > 0:
        other = max(v for k, v in out["dist"].items() if k != gold)
        assert out["dist"][gold] - other >= MARGIN - 1e-9


def test_enforce_margin_mixes_toward_gold_only_as_much_as_needed():
    p = np.array([0.4, 0.45, 0.1, 0.05])
    q = enforce_margin(p, 0, 0.15)
    assert abs(q[0] - q[1] - 0.15) < 1e-9 and abs(q.sum() - 1) < 1e-9
    ok = np.array([0.7, 0.2, 0.05, 0.05])
    assert np.allclose(enforce_margin(ok, 0, 0.15), ok)


def test_sord_is_unimodal_at_gold():
    q = sord(5, 2, phi=1.0)
    assert q.argmax() == 2 and abs(q.sum() - 1) < 1e-9 and q[1] == pytest.approx(q[3]) and q[1] > q[0]


def test_r1_consensus():
    out = arbitrate(_row(), {"a": .7, "b": .3}, {"a": .9, "b": .05, "c": .03, "d": .02}, [J()], issue=False)
    assert out["rule"] == "R1" and out["weight"] == 1.0 and out["dist"]["a"] >= 0.8
    _check(out)


def test_r2_open_teacher_backs_gold_against_kev():
    out = arbitrate(_row(), {"a": .8, "b": .2}, {"a": .2, "b": .7, "c": .05, "d": .05}, [], issue=False)
    assert out["rule"] == "R2" and out["weight"] == 1.0
    _check(out)


def test_r4_prunes_only_with_every_signal():
    pf = {"a": .05, "b": .9, "c": .05}
    pk = {"a": .1, "b": .8, "c": .05, "d": .05}
    no = [J("no", issue="wrong_label")] * 3
    assert arbitrate(_row(), pf, pk, no, issue=True)["rule"] == "R4"
    assert arbitrate(_row(), pf, pk, no, issue=True)["weight"] == 0.0
    assert arbitrate(_row(), pf, pk, no, issue=False)["rule"] != "R4"  # cleanlab must agree
    assert arbitrate(_row(), pf, pk, no[:2] + [J("borderline")], issue=True)["rule"] != "R4"
    assert arbitrate(_row(), pf, pk, no[:1], issue=True)["rule"] != "R4"  # needs >= 2 parsed judgements


def test_r3_ambiguous_keeps_gold_argmax_with_margin_and_lower_weight():
    pf = {"a": .3, "b": .6, "c": .1}
    out = arbitrate(_row(), pf, {"a": .2, "b": .7, "c": .05, "d": .05}, [J("yes", "genuine")] * 3, issue=True)
    assert out["rule"] == "R3" and out["weight"] == 0.7
    _check(out)


def test_r5_teachers_disagree_with_each_other_and_gold():
    out = arbitrate(_row(), {"a": .2, "b": .7, "c": .1}, {"a": .1, "b": .1, "c": .75, "d": .05}, [J()], issue=False)
    assert out["rule"] == "R5" and out["weight"] == 0.5
    _check(out)


def test_unrelabelled_rows_keep_v1_target_with_margin_floor():
    v1 = {"a": .4, "b": .35, "c": .15, "d": .1}
    out = arbitrate(_row(), None, {"a": .3, "b": .6, "c": .05, "d": .05}, [], issue=False, v1=v1)
    assert out["rule"] == "R6" and out["weight"] == 1.0
    _check(out)


def test_score_rows_use_sord_instead_of_one_hot():
    row = {**_row("c", "score"), "options": [{"key": str(i)} for i in range(5)]}
    row["gold"] = "2"
    pf = {str(i): v for i, v in enumerate([.05, .15, .6, .15, .05])}
    pk = {str(i): v for i, v in enumerate([.05, .15, .6, .15, .05])}
    out = arbitrate(row, pf, pk, [J()], issue=False)
    assert out["dist"]["1"] > out["dist"]["0"] and out["dist"]["1"] > 0.1  # neighbours keep real mass


def test_temperature_fit_and_restrict():
    rng = np.random.default_rng(0)
    pairs = []
    for _ in range(400):  # over-confident teacher: right 70% of the time but always says 0.99
        gold = int(rng.integers(3))
        top = gold if rng.random() < 0.7 else (gold + 1) % 3
        p = np.full(3, 0.005)
        p[top] = 0.99
        pairs.append(({k: float(v) for k, v in zip("xyz", p, strict=True)}, "xyz"[gold]))
    T = fit_temperature(pairs)
    assert T > 1.5
    q = apply_temperature({"x": .99, "y": .005, "z": .005}, T)
    assert q["x"] < 0.99 and abs(sum(q.values()) - 1) < 1e-9
    r = restrict({"a": .5, "b": .3, "c": .2}, ["c", "a"])
    assert list(r) == ["c", "a"] and r["a"] == pytest.approx(.5 / .7, abs=1e-3)


def test_retarget_items_keeps_subsets_drops_pruned_and_sets_weights():
    from mayaz.data.arbitrate import retarget_items
    from mayaz.data.schema import validate_item
    base = {"source": "s", "type": "choice", "state": "x", "question": "q", "gold": "a", "hard_negatives": []}
    items = [
        {**base, "id": "r1#2", "group": "r1", "options": [{"key": "a", "text": "A"}, {"key": "b", "text": "B"}],
         "target": {"a": .55, "b": .45}, "meta": {"row_id": "r1", "n_options": 2, "bucket": "2", "disputed": True,
                                                  "label_source": "teacher_gold_mix"}},
        {**base, "id": "r2#2", "group": "r2", "options": [{"key": "a", "text": "A"}, {"key": "c", "text": "C"}],
         "target": {"a": .9, "c": .1}, "meta": {"row_id": "r2", "n_options": 2, "bucket": "2", "disputed": False,
                                                "label_source": "teacher"}},
        {**base, "id": "r3#2", "group": "r3", "options": [{"key": "a", "text": "A"}, {"key": "d", "text": "D"}],
         "target": {"a": .9, "d": .1}, "meta": {"row_id": "r3", "n_options": 2, "bucket": "2", "disputed": False,
                                                "label_source": "teacher"}},
    ]
    results = {"r1": {"dist": {"a": .5, "b": .2, "c": .2, "d": .1}, "weight": 0.7, "rule": "R3"},
               "r2": {"dist": {"a": .5, "b": .2, "c": .2, "d": .1}, "weight": 0.0, "rule": "R4"}}
    out = retarget_items(items, results)
    assert [x["id"] for x in out] == ["r1#2", "r3#2"]  # r2 pruned, r3 (no result) unchanged
    assert [o["key"] for o in out[0]["options"]] == ["a", "b"]
    assert out[0]["target"]["a"] == pytest.approx(.5 / .7, abs=2e-3)
    assert out[0]["meta"]["weight"] == 0.7 and out[0]["meta"]["rule"] == "R3"
    assert out[1] == items[2]
    assert all(validate_item(x) == [] for x in out)
