"""scripts/build_paws_pairs.py: the paired PAWS block (g19)."""
import importlib.util
from collections import Counter
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("build_paws_pairs", ROOT / "scripts" / "build_paws_pairs.py")
P = importlib.util.module_from_spec(spec)
spec.loader.exec_module(P)


def _rows(n_groups=40):
    """Sentence-1 groups: even groups hold, for each gold, a same-bag row (the words of sentence 1 reordered) and a
    different-bag row; odd groups only paraphrases (ineligible)."""
    rows, rid = [], 0
    for g in range(n_groups):
        s1 = f"Sentence number {g} about a town ."
        same = f"about a town Sentence number {g} ."
        kinds = ((1, same), (1, None), (0, same), (0, None)) if g % 2 == 0 else ((1, None), (1, None))
        for lab, s2 in kinds:
            rows.append({"id": rid, "sentence1": s1, "sentence2": s2 or f"variant {rid} of sentence {g} .",
                         "label": lab})
            rid += 1
    return rows


def _train(rows, picked_ids):
    other = [{"id": f"b{i}", "meta": {"block": "base"}} for i in range(5)]
    paws = [P.paws_item(r) for r in rows if r["id"] in picked_ids]
    return other[:2] + paws + other[2:]


def test_every_item_has_an_opposite_gold_partner_and_each_gold_is_half_same_bag():
    rows = _rows()
    items, info = P.pick_pairs(rows, set(), 12)
    assert info["items"] == 24 and info["eligible_groups"] == 20
    by = {}
    for r in items:
        by.setdefault(P.cgroup_of(r), []).append(r["label"])
    assert all(sorted(v) == [0, 1] for v in by.values()) and len(by) == 12
    assert info["same_bag_of_words"] == {"true|True": 6, "true|False": 6, "false|True": 6, "false|False": 6}
    with pytest.raises(ValueError, match="eligible"):
        P.pick_pairs(rows, set(), 24)


def test_rebuild_keeps_size_other_items_and_previous_paws_items_where_possible():
    rows = _rows()
    old_ids = {0, 2, 8, 4}  # 0 / 2: same-bag yes and no of group 0, 8: same-bag yes of group 2, 4: group 1 (ineligible)
    train = _train(rows, old_ids)
    out, info = P.rebuild(train, rows)
    assert [it for it in out if it["meta"]["block"] == "base"] == [it for it in train if it["meta"]["block"] == "base"]
    paws = [it for it in out if it["meta"]["block"] == "paws"]
    assert len(paws) == 4 and info["yes_rate"] == 0.5 and info["cgroups_with_both_golds"] == 2
    assert info["cgroup_sizes"] == {2: 2}
    assert {"v2/paws/0", "v2/paws/2"} <= {it["id"] for it in paws}  # group 0's kept pair, in the (same, same) cell
    assert info["kept_items"] >= 2
    assert {it["id"]: it["meta"]["same_bag_of_words"] for it in paws}["v2/paws/0"] is True


def test_items_keep_the_r7_format_and_the_build_is_deterministic():
    rows = _rows()
    it = P.paws_item(rows[0])
    assert it["meta"]["template"] == "paws" and it["meta"]["block"] == "paws"
    assert it["meta"]["cgroup"].startswith("paws|")
    assert it["target"]["true"] == pytest.approx(0.9) and it["gold"] == "true"
    a, _ = P.pick_pairs(rows, set(), 8)
    b, _ = P.pick_pairs(list(reversed(rows)), set(), 8)
    assert [r["id"] for r in a] == [r["id"] for r in b]
    assert Counter(r["label"] for r in a) == {1: 8, 0: 8}


def test_excluded_rows_are_never_taken():
    rows = _rows()
    ex = {r["id"] for r in rows if r["sentence1"].startswith("Sentence number 0 ")}
    items, info = P.pick_pairs(rows, set(), 12, exclude=ex)
    assert not ex & {r["id"] for r in items} and info["excluded_rows"] == len(ex)


def _skewed_rows():
    """2 groups with all four cells, 10 with (yes same-bag, no same-bag | yes different-bag), 10 with only a
    different-bag pair: the (yes same-bag, no different-bag) cell has 2 groups."""
    rows, rid = [], 0
    for g in range(22):
        s1 = f"Sentence number {g} about a town ."
        same = f"about a town Sentence number {g} ."
        kinds = (((1, same), (1, None), (0, same), (0, None)) if g < 2 else
                 ((1, same), (1, None), (0, same)) if g < 12 else ((1, None), (0, None)))
        for lab, s2 in kinds:
            rows.append({"id": rid, "sentence1": s1, "sentence2": s2 or f"variant {rid} of sentence {g} .",
                         "label": lab})
            rid += 1
    return rows


def test_fill_keeps_both_golds_same_bag_rates_equal_where_half_is_impossible():
    rows = _skewed_rows()
    with pytest.raises(ValueError, match="eligible"):
        P.pick_pairs(rows, set(), 16)
    items, info = P.pick_pairs(rows, set(), 16, fill=True)
    assert info["items"] == 32 and len({P.cgroup_of(r) for r in items}) == 16
    sb = info["same_bag_of_words"]
    assert sb["true|True"] == sb["false|True"] and sb["true|False"] == sb["false|False"]
    cells = info["pairs_per_cell"]
    assert cells["yes_sb=True|no_sb=False"] == cells["yes_sb=False|no_sb=True"] == 2
    with pytest.raises(ValueError, match="eligible"):
        P.pick_pairs(rows, set(), 40, fill=True)
