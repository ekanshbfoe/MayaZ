"""scripts/build_genb2_mix.py: Gen B' keeps every train_h3 block but V1 base, adds train_r2's WANLI and HelpSteer2,
and drops exactly as many base choice/score items in whole rows that train_r2 had left out."""
import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("bg2", ROOT / "scripts/build_genb2_mix.py")
B = importlib.util.module_from_spec(spec)
spec.loader.exec_module(B)


def _it(iid, block, source="x", typ="choice", row=None, group=None):
    meta = {"block": block}
    if row:
        meta["row_id"] = row
    return {"id": iid, "source": source, "type": typ, "group": group or iid, "meta": meta}


def _h3():
    return [_it("a1", "base", row="ra", group="ga"), _it("a2", "base", row="ra", group="ga"),
            _it("b1", "base", row="rb"), _it("c1", "base", row="rc"), _it("d1", "base", row="rd"),
            _it("q1", "base", "boolq", "noul", row="rq"), _it("n1", "base", "aegis", "noul", row="rn"),
            _it("p1", "paws", "paws", "noul")]


def _r2():
    return [_it("d1", "base", row="rd"), _it("w1", "wanli", "wanli"), _it("w2", "wanli", "wanli"),
            _it("h1", "helpsteer2", "helpsteer2", "noul")]


def test_drops_whole_rows_never_yes_no_or_boolq_and_r2_items_last():
    drop = B.drop_rows(_h3(), {"d1"}, 3)
    assert len(drop) == 3 and not drop & {"q1", "n1", "p1", "d1"}
    assert ("a1" in drop) == ("a2" in drop)
    assert B.drop_rows(_h3(), {"d1"}, 5) == {"a1", "a2", "b1", "c1", "d1"}


def test_not_enough_droppable_items_raises():
    with pytest.raises(ValueError):
        B.drop_rows(_h3(), {"d1"}, 6)


def test_assemble_keeps_size_and_non_base_blocks_and_adds_judgement_items():
    items, st = B.assemble(_h3(), _r2())
    ids = {x["id"] for x in items}
    assert len(items) == len(_h3()) and {"w1", "w2", "h1", "p1", "q1", "n1"} <= ids
    assert st["dropped"] == 3 and st["added_by_block"] == {"wanli": 2, "helpsteer2": 1}


def test_swap_takes_a_block_whole_from_r2_and_base_pays_for_the_extra_items():
    h3 = _h3() + [_it("i1", "injection", "jailbreak", "noul", group="ga")]
    r2 = _r2() + [_it("i1", "injection", "jailbreak", "noul", group="ga"),
                  _it("i1b", "injection", "jailbreak", "noul", group="ga")]
    items, st = B.assemble(h3, r2, ("injection",))
    ids = {x["id"] for x in items}
    assert len(items) == len(h3) and {"i1", "i1b", "p1"} <= ids
    assert st["dropped"] == 4 and st["swapped_from_r2"] == {"injection": 2}


def test_swap_grows_keeps_base_and_enlarges_the_mix():
    h3 = _h3() + [_it("i1", "injection", "jailbreak", "noul", group="ga")]
    r2 = _r2() + [_it("i1", "injection", "jailbreak", "noul", group="ga"),
                  _it("i1b", "injection", "jailbreak", "noul", group="ga")]
    items, st = B.assemble(h3, r2, ("injection",), swap_grows=True)
    assert len(items) == len(h3) + 1 and st["dropped"] == 3 and st["swapped_from_r2"] == {"injection": 2}
