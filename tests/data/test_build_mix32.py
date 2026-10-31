"""scripts/build_mix32.py: block selection drops protected, duplicate and invalid items before taking its size."""
import importlib.util
from collections import Counter
from pathlib import Path

import pytest

from mayaz.data import v2mix as M

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("build_mix32", ROOT / "scripts/build_mix32.py")
BM = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(BM)


class _Prot:
    def reason(self, it):
        return "protected_near" if "secret" in it["state"] else None


def _it(i, state):
    return M.make_item(f"x/{i}", "boolq", f"g{i}", "noul", state, "Is it so?", [("true", None), ("false", None)],
                       M.smoothed(["true", "false"], "true"), "true")


def test_take_skips_protected_duplicates_and_known_ids():
    cands = [_it(0, "a secret state"), _it(1, "state one"), _it(2, "state one"), _it(3, "state three"),
             _it(4, "state four")]
    seen, drops = {"x/3"}, Counter()
    out = BM.take(cands, 2, _Prot(), "yesno32", seen, drops)
    assert [it["id"] for it in out] == ["x/1", "x/4"] and all(it["meta"]["block"] == "yesno32" for it in out)
    assert drops == Counter({"protected_near": 1, "duplicate_state": 1, "duplicate_id": 1})
    with pytest.raises(SystemExit, match="clean items"):
        BM.take([_it(9, "secret again")], 1, _Prot(), "yesno32", set(), Counter())


def test_sizes_reach_about_100k_over_r9():
    assert sum(n for b in BM.SIZES.values() for n in b.values()) + 57_388 == 100_388


def test_take_balanced_keeps_yes_no_even_after_drops():
    cands = [_it(i, f"state {i}") for i in range(6)]
    for i, it in enumerate(cands):
        it["gold"] = "true" if i < 4 else "false"
    cands[0]["state"] = "a secret state"
    out = BM.take_balanced(cands, 4, _Prot(), "yesno32", set(), Counter())
    assert sorted(it["gold"] for it in out) == ["false", "false", "true", "true"]
