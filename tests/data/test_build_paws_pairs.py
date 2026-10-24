"""scripts/build_paws_pairs.py: the paired PAWS block (g19)."""
import importlib.util
from collections import Counter
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("build_paws_pairs", ROOT / "scripts" / "build_paws_pairs.py")
P = importlib.util.module_from_spec(spec)
spec.loader.exec_module(P)


def _rows(n_groups=30):
    """Sentence-1 groups: even groups hold a paraphrase and two non-paraphrases, odd ones only paraphrases."""
    rows, rid = [], 0
    for g in range(n_groups):
        s1 = f"Sentence number {g} about a town ."
        labels = (1, 0, 0) if g % 2 == 0 else (1, 1)
        for lab in labels:
            rows.append({"id": rid, "sentence1": s1, "sentence2": f"variant {rid} of sentence {g} .", "label": lab})
            rid += 1
    return rows


def _train(rows, picked_ids):
    other = [{"id": f"b{i}", "meta": {"block": "base"}} for i in range(5)]
    paws = [P.paws_item(r) for r in rows if r["id"] in picked_ids]
    return other[:2] + paws + other[2:]


def test_every_item_has_an_opposite_gold_partner_in_its_cgroup():
    rows = _rows()
    items, info = P.pick_pairs(rows, set(), 10)
    assert info["items"] == 20 and info["eligible_groups"] == 15
    by = {}
    for r in items:
        by.setdefault(P.cgroup_of(r), []).append(r["label"])
    assert all(sorted(v) == [0, 1] for v in by.values()) and len(by) == 10
    with pytest.raises(ValueError, match="eligible"):
        P.pick_pairs(rows, set(), 16)


def test_rebuild_keeps_size_other_items_and_previous_paws_items_where_possible():
    rows = _rows()
    old_ids = {0, 3, 6, 1}  # 0: yes of group 0, 3: yes of group 1 (ineligible), 6: yes of group 2, 1: no of group 0
    train = _train(rows, old_ids)
    out, info = P.rebuild(train, rows)
    assert [it for it in out if it["meta"]["block"] == "base"] == [it for it in train if it["meta"]["block"] == "base"]
    paws = [it for it in out if it["meta"]["block"] == "paws"]
    assert len(paws) == 4 and info["yes_rate"] == 0.5 and info["cgroups_with_both_golds"] == 2
    assert info["cgroup_sizes"] == {2: 2}
    assert {"v2/paws/0", "v2/paws/6"} & {it["id"] for it in paws} == {"v2/paws/0", "v2/paws/6"}
    assert info["kept_items"] == 3  # 0 and 1 (both halves of group 0) and 6
    assert {"v2/paws/1"} <= {it["id"] for it in paws}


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
