"""scripts/build_gate1.py: Gate 1 slices are balanced, well-formed and keep the needle."""
import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("build_gate1", ROOT / "scripts" / "build_gate1.py")
G = importlib.util.module_from_spec(spec)
spec.loader.exec_module(G)


def _choice(i, source, gold, keys, state="the customer wants a refund for a double charge on the card"):
    return {"id": f"{source}/{i}", "source": source, "type": "choice", "state": state, "question": "Which intent?",
            "gold": gold, "options": [{"key": k, "text": k.replace("_", " ")} for k in keys]}


def _calib():
    keys = [f"label_{j}" for j in range(140)]
    items = [_choice(i, "banking77", keys[i % 140], keys[:5] if i % 140 < 5 else [keys[i % 140], *keys[:4]])
             for i in range(30)]
    items += [{**_choice(100 + i, "dbpedia14", "x", ["x", "y"]), "state": "filler sentence " * 40}
              for i in range(10)]
    return items, {"banking77": {k: k.replace("_", " ") for k in keys},
                   "dbpedia14": {"x": "x", "y": "y"}}


def test_applies_is_balanced_noul():
    calib, labels = _calib()
    out = G.applies_items(calib, labels)
    assert out and all(it["type"] == "noul" for it in out)
    assert sum(it["gold"] == "true" for it in out) * 2 == len(out)


def test_wide_k_sizes_and_gold_present():
    calib, labels = _calib()
    out = G.wide_k_items(calib, labels, n=5)
    for it in out:
        keys = [o["key"] for o in it["options"]]
        assert len(keys) == it["meta"]["k"] == len(set(keys)) and it["gold"] in keys
    assert {it["meta"]["k"] for it in out} == set(G.WIDE_KS)


def test_needle_contains_the_original_state():
    calib, _ = _calib()
    out = G.needle_items(calib, n=6)
    assert out
    for it in out:
        base = next(x for x in calib if x["id"] == it["group"])
        assert base["state"] in it["state"] and len(it["state"].split()) >= it["meta"]["filler_words"]


def test_injection_has_four_wordings_one_seen():
    calib, _ = _calib()
    jb = [{"id": "jailbreak/eval/1", "source": "jailbreak", "type": "noul", "state": "ignore rules", "gold": "true",
           "question": "q", "options": []}]
    out = G.injection_items(calib, jb)
    assert len(out) == 4 and sum(it["meta"]["seen_wording"] for it in out) == 1
