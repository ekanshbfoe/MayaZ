"""V2.2: out-of-fold folds by group, and full-option probe items for Cleanlab's fixed-K matrix."""
from collections import Counter

from mayaz.clean.oof import PROBE_SUFFIX, probe_item
from mayaz.data.schema import validate_item
from mayaz.data.sources import Row
from mayaz.data.split import assign_fold


def _row(n: int, gold: int = 3) -> Row:
    keys = [f"k{i}" for i in range(n)]
    return Row(row_id="src/train/7", source="src", split="train", type="choice", state="some text",
               question="Which one?", options=[{"key": k, "text": f"label {k}"} for k in keys],
               gold=keys[gold], group="src/train/7")


def test_assign_fold_is_deterministic_and_balanced():
    groups = [f"g/{i}" for i in range(5000)]
    f = [assign_fold(g) for g in groups]
    assert f == [assign_fold(g) for g in groups]
    c = Counter(f)
    assert set(c) == set(range(5)) and min(c.values()) > 900


def test_probe_keeps_full_option_set_when_it_fits():
    r = _row(14)
    it = probe_item(r, {o["key"]: 1 / 14 for o in r.options})
    assert it["id"] == r.row_id + PROBE_SUFFIX
    assert [o["key"] for o in it["options"]] == [o["key"] for o in r.options]
    assert it["meta"]["n_full"] == 14 and it["meta"]["row_id"] == r.row_id
    assert validate_item(it) == []


def test_probe_above_64_keeps_gold_and_teacher_top_distractors():
    r = _row(150, gold=149)
    teacher = {o["key"]: (10.0 if i in (5, 6) else 1e-3) for i, o in enumerate(r.options)}
    it = probe_item(r, teacher)
    keys = [o["key"] for o in it["options"]]
    assert len(keys) == 64 and "k149" in keys and {"k5", "k6"} <= set(keys)
    assert it["meta"]["n_full"] == 150
    assert abs(sum(it["target"].values()) - 1) < 1e-9
    assert validate_item(it) == []


def test_probe_without_teacher_uses_soft_gold_or_uniform():
    r = _row(5)
    assert abs(sum(probe_item(r, None)["target"].values()) - 1) < 1e-9
