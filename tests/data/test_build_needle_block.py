import importlib.util
from pathlib import Path

from mayaz.model.render import TextEncoder

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("build_needle_block", ROOT / "scripts/build_needle_block.py")
nb = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(nb)


def _item(i: int, src: str, state: str, typ: str = "choice") -> dict:
    return {"id": f"{src}/{i}", "source": src, "group": f"{src}/g{i}", "type": typ, "state": state,
            "question": "Which topic?", "options": [{"key": "a", "text": "Topic a"}, {"key": "b", "text": "Topic b"}],
            "target": {"a": 0.9, "b": 0.1}, "gold": "a", "hard_negatives": [], "meta": {"block": "base"}}


def _filler(i: int) -> str:
    return " ".join(f"filler{i}w{j}" for j in range(80))


def test_views_keep_labels_and_put_the_needle_inside_the_512_window():
    tok = TextEncoder()
    items = [_item(i, "dbpedia14", _filler(i)) for i in range(40)]
    items += [_item(100 + i, "massive", f"please book a table for {i} people at the corner place tonight")
              for i in range(6)]
    items.append({**_item(200, "massive", "short"), "meta": {"block": "paws"}})  # not base: never a needle
    views, rep = nb.build(items, 3, tok, min_filler=10)
    assert rep["views"] == 3 and len({v["group"] for v in views}) == 3
    for v in views:
        orig = next(it for it in items if it["id"] == v["meta"]["view_of"])
        assert v["id"] == orig["id"] + "/needle" and v["meta"]["block"] == "needle"
        assert (v["target"], v["gold"], v["options"], v["question"], v["group"]) == (
            orig["target"], orig["gold"], orig["options"], orig["question"], orig["group"])
        assert orig["state"] in v["state"] and len(v["state"].split()) >= 600
        assert nb.inside(v, orig["state"], tok)
    assert views == nb.build(items, 3, tok, min_filler=10)[0]  # deterministic
