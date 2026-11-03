"""scripts/build_intent_soft.py: the Gen 4 intent block and pilot fold share no group and keep only K <= 26, no MTOP."""
import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("build_intent_soft", ROOT / "scripts/build_intent_soft.py")
BI = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(BI)


def _it(i, src, k=4, block="intent32", group=None):
    return {"id": f"{src}/{i}#2", "source": src, "group": group or f"{src}/{i}", "options": [{"key": str(j)}
                                                                                          for j in range(k)],
            "gold": "0", "meta": {"block": block}}


def test_split_is_group_disjoint_balanced_and_filtered():
    items = [_it(i, s) for s in BI.SOURCES for i in range(40)]
    items += [_it(i, s, group=f"{s}/{i}") for s in BI.SOURCES for i in range(5)]  # repeated groups
    items += [_it(900 + i, "mtop") for i in range(50)] + [_it(950 + i, "banking77", k=27) for i in range(50)]
    items += [_it(990 + i, "banking77", block="base") for i in range(50)]
    blk, fold, fold2 = BI.split(items, fold_per_source=5, block=30)
    assert len(fold) == 15 and len(blk) == 30 and {it["source"] for it in blk} == set(BI.SOURCES)
    assert not {it["group"] for it in blk} & {it["group"] for it in fold}
    assert len({it["group"] for it in blk}) == 30 and all(len(it["options"]) <= 26 for it in blk + fold)
    assert all(it["meta"]["block"] == "intent_soft" for it in blk)
    assert len(fold2) == 15 and not {it["group"] for it in fold2} & {it["group"] for it in blk + fold}
    assert BI.split(items, fold_per_source=5, block=30) == (blk, fold, fold2)  # deterministic
    with pytest.raises(SystemExit, match="groups"):
        BI.split(items, fold_per_source=5, block=300)
