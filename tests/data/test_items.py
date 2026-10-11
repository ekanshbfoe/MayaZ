from collections import Counter

import numpy as np
import pytest

from mayaz.data.items import (
    FLOOR,
    allowed_buckets,
    assign_buckets,
    derive_items,
    row_target,
)
from mayaz.data.schema import validate_item
from mayaz.data.sources import Row
from mayaz.eval.metrics import bucket_of


def row(n=77, gold="k0", rtype="choice", source="banking77", rid="banking77/train/1", gold_dist=None):
    keys = [f"k{i}" for i in range(n)] if rtype != "noul" else ["false", "true"]
    return Row(row_id=rid, source=source, split="train", type=rtype, state="some state", question="q?",
               options=[{"key": k, "text": f"text {k}"} for k in keys], gold=gold, group=rid, gold_dist=gold_dist)


def teacher(keys, top="k0", top_p=0.6, second=None):
    p = {k: (1 - top_p) / (len(keys) - 1) for k in keys}
    p[top] = top_p
    if second:
        p[second], p[keys[-1]] = p[second] + 0.1, p[keys[-1]] - 0.1
    return p


@pytest.mark.parametrize("rtype,n,source,expected", [
    ("noul", 2, "boolq", ["2"]),
    ("score", 5, "amazon_reviews", ["3-5"]),
    ("choice", 3, "snli", ["2", "3-5"]),
    ("choice", 9, "cfpb", ["2", "3-5", "6-20"]),
    ("choice", 77, "banking77", ["2", "3-5", "6-20", "21+"]),
    ("choice", 4, "typed_decisions", ["3-5"]),
    ("score", 2, "typed_decisions", ["2"]),
])
def test_allowed_buckets(rtype, n, source, expected):
    assert allowed_buckets(rtype, n, source) == expected


def test_assign_buckets_deterministic_and_uniform_within_2pct():
    allowed = ["2", "3-5", "6-20", "21+"]
    a = [assign_buckets(f"r/{i}", allowed, 1, seed=7)[0] for i in range(10000)]
    assert a == [assign_buckets(f"r/{i}", allowed, 1, seed=7)[0] for i in range(10000)]
    c = Counter(a)
    assert all(abs(c[b] / 10000 - 0.25) <= 0.02 for b in allowed)


def test_assign_two_buckets_are_distinct():
    for i in range(200):
        b = assign_buckets(f"r/{i}", ["2", "3-5", "6-20"], 2, seed=0)
        assert len(set(b)) == 2


def test_row_target_rules():
    r = row(n=4)
    keys = [o["key"] for o in r.options]
    agree = teacher(keys, top="k0")
    dist, src, disputed = row_target(r, agree)
    assert src == "teacher" and not disputed and dist == pytest.approx(agree)
    dis = teacher(keys, top="k2", top_p=0.7)
    dist, src, disputed = row_target(r, dis)
    assert disputed and src == "teacher_gold_mix"
    assert max(dist, key=dist.get) == "k0"
    assert dist["k2"] == pytest.approx(0.35) and dist["k0"] == pytest.approx(0.5 + 0.5 * dis["k0"])
    soft = row(n=4, source="typed_decisions", gold_dist={"k0": 0.5, "k1": 0.5, "k2": 0.0, "k3": 0.0})
    dist, src, disputed = row_target(soft, None)
    assert src == "gold_soft" and dist["k2"] == 0.0
    with pytest.raises(ValueError):
        row_target(r, None)


def test_derived_items_are_valid_and_respect_buckets():
    r = row(n=77)
    keys = [o["key"] for o in r.options]
    dist, src, disp = row_target(r, teacher(keys, top="k0", second="k5"))
    items = derive_items(r, dist, src, disp, n_items=2, seed=3)
    assert len(items) == 2 and len({it["meta"]["bucket"] for it in items}) == 2
    for it in items:
        assert validate_item(it) == [], validate_item(it)
        k = it["meta"]["n_options"]
        assert bucket_of(k) == it["meta"]["bucket"] and k <= 64
        assert it["gold"] == "k0" and "k0" in it["target"]
        assert min(it["target"].values()) >= FLOOR / 2
        if k >= 3:
            assert "k5" in it["hard_negatives"], "teacher's top distractor should be mined"
        assert it["group"] == r.group and it["source"] == "banking77"


def test_targets_are_restricted_and_renormalised():
    r = row(n=3, source="snli")
    dist = {"k0": 0.6, "k1": 0.3, "k2": 0.1}
    [it] = [x for x in derive_items(r, dist, "teacher", False, n_items=2, seed=0) if x["meta"]["n_options"] == 2]
    other = next(k for k in it["target"] if k != "k0")
    assert it["target"]["k0"] / it["target"][other] == pytest.approx(0.6 / dist[other], rel=1e-2)


def test_typed_decisions_keep_full_option_set_and_zero_gold_is_floored():
    r = row(n=4, source="typed_decisions", gold_dist={"k0": 0.5, "k1": 0.4, "k2": 0.1, "k3": 0.0})
    dist, src, disp = row_target(r, None)
    [it] = derive_items(r, dist, src, disp, n_items=1, seed=0)
    assert it["meta"]["n_options"] == 4 and validate_item(it) == [] and it["target"]["k3"] > 0


def test_gold_position_is_shuffled():
    pos = []
    for i in range(400):
        r = row(n=5, rid=f"snli/train/{i}", source="clinc150")
        d = {o["key"]: 0.2 for o in r.options}
        d["k0"] = 0.6
        d = {k: v / sum(d.values()) for k, v in d.items()}
        for it in derive_items(r, d, "teacher", False, n_items=1, seed=1):
            pos.append([o["key"] for o in it["options"]].index("k0") / (it["meta"]["n_options"] - 1))
    assert 0.42 < float(np.mean(pos)) < 0.58
