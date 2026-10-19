import importlib.util
from pathlib import Path

from mayaz.data.dedupe import exact_key, minhash_signature

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("build_yesno_dev", ROOT / "scripts/build_yesno_dev.py")
ynd = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ynd)


def _item(fam: str, i: int, state: str, gold: str = "true") -> dict:
    return {"id": f"proxy/{fam}/{i}", "source": "boolq" if fam == "fact" else "helpsteer2", "group": f"{fam}/g{i}",
            "type": "noul", "state": state, "question": "Is it so?", "options": [{"key": "true", "text": "yes"},
                                                                               {"key": "false", "text": "no"}],
            "target": {"true": 0.99, "false": 0.01} if gold == "true" else {"true": 0.01, "false": 0.99},
            "gold": gold, "hard_negatives": [], "meta": {"family": fam, "n_options": 2, "bucket": "2"}}


def _text(i: int) -> str:
    return " ".join(f"word{i}x{j} token{i * 7 + j}" for j in range(30))


def test_select_drops_proxy_overlap_and_near_duplicates_and_fills_in_ratio():
    fact = [_item("fact", i, _text(i)) for i in range(6)]
    adeq = [_item("adequacy", 100 + i, _text(100 + i), "false") for i in range(3)]
    protected = _text(2)
    keys = {"gate1": {exact_key(_text(3), "")}}
    sigs = {"gate1": minhash_signature(protected)[None, :]}
    fact.append(_item("fact", 50, _text(4)))  # same state as fact/4 -> duplicate_state
    out, rep = ynd.select({"fact": fact, "adequacy": adeq}, 6, {"proxy/fact/0"}, {"adequacy/g101"}, keys, sigs)
    ids = {it["id"] for it in out}
    assert "proxy/fact/0" not in ids and "proxy/adequacy/101" not in ids
    assert "proxy/fact/2" not in ids and "proxy/fact/3" not in ids
    assert rep["fact"]["dropped"] == {"duplicate_state": 1, "exact:gate1": 1, "in_proxy_dev": 1, "near:gate1": 1}
    assert rep["fact"]["eligible"] == 3 and rep["adequacy"]["eligible"] == 2
    assert rep["fact"]["kept"] + rep["adequacy"]["kept"] == len(out) == 5  # fewer eligible than n: all kept
    assert rep["adequacy"]["gold"] == {"false": 2}


def test_select_caps_at_n_in_pool_ratio():
    fact = [_item("fact", i, _text(i)) for i in range(8)]
    adeq = [_item("adequacy", 100 + i, _text(100 + i)) for i in range(4)]
    out, rep = ynd.select({"fact": fact, "adequacy": adeq}, 6, set(), set(), {}, {})
    assert (rep["fact"]["kept"], rep["adequacy"]["kept"]) == (4, 2)
    assert [it["id"] for it in out][:4] == [f"proxy/fact/{i}" for i in range(4)]  # salted order kept
