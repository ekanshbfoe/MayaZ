"""scripts/build_dualteacher_folds.py: Phase 1b folds (by group, stratified), teacher assignment, exclusion keys."""
import importlib.util
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("bdf", ROOT / "scripts/build_dualteacher_folds.py")
F = importlib.util.module_from_spec(spec)
spec.loader.exec_module(F)


def _it(i, block, source, gold, group=None, typ="noul"):
    keys = ["entailment", "neutral", "contradiction"] if source == "wanli" else ["true", "false"]
    return {"id": f"{block}/{i}", "source": source, "group": group or f"g{i}", "type": typ,
            "state": f"Premise: a reasonably long premise number {i} here.\nHypothesis: hyp {i} of decent length.",
            "question": "q?", "options": [{"key": k} for k in keys], "gold": gold,
            "meta": {"block": block, "label_source": "gold_v2"}}


def _mix():
    items = [_it(i, "wanli", "wanli", ["entailment", "neutral", "contradiction"][i % 3], typ="choice")
             for i in range(60)]
    items += [_it(100 + i, "helpsteer2", "helpsteer2", ["true", "false"][i % 2]) for i in range(40)]
    items += [_it(200 + i, "base", "boolq", "true", group=f"bq{i // 2}") for i in range(40)]  # two views per row
    items += [_it(300 + i, "paws", "paws", ["true", "false"][i % 2]) for i in range(20)]
    items += [_it(400 + i, "base", "jailbreak", "true") for i in range(10)]
    items += [_it(500 + i, "musique", "musique", "a", typ="choice") for i in range(5)]
    return items


def test_selects_the_planned_items_and_teachers():
    rows = F.teacher_rows(_mix())
    by = Counter((r["source"], tuple(r["teachers"]), r["relabel"]) for r in rows)
    assert by == {("wanli", ("deberta",), True): 60, ("helpsteer2", ("qwen",), True): 40,
                  ("boolq", ("deberta", "qwen"), True): 40, ("paws", ("deberta",), False): 20}
    assert {r["task"] for r in rows} == {"nli", "hs2", "boolq", "paws"}


def test_folds_never_split_a_group_and_are_balanced():
    rows = F.teacher_rows(_mix())
    F.assign_folds(rows, k=5, salt="t")
    per_group = {}
    for r in rows:
        assert per_group.setdefault(r["group"], r["fold"]) == r["fold"]
    for task in ("nli", "hs2", "paws"):
        c = Counter(r["fold"] for r in rows if r["task"] == task)
        assert set(c) == set(range(5)) and max(c.values()) - min(c.values()) <= 3
    assert F.assign_folds(F.teacher_rows(_mix()), 5, "t") == F.assign_folds(F.teacher_rows(_mix()), 5, "t")


def test_labels_index_the_task_keys():
    r = {x["id"]: x for x in F.teacher_rows(_mix())}
    assert r["wanli/2"]["label"] == 2 and r["helpsteer2/101"]["label"] == 1 and r["base/200"]["label"] == 0
