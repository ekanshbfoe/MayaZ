"""V2.6: minimal-pair seeds, generation prompts, parsing, and the verification / dedupe / leakage filters."""
import pytest

from mayaz.gen.filter import cap_per_cell, leakage_flags, verified
from mayaz.gen.pairs import GEN_SOURCES, generation_messages, parse_generation, select_seeds, to_item


def _rec(i, source="banking77", gold="a", pred="a", issue=False, quality=0.9):
    return {"row_id": f"{source}/train/{i}", "source": source, "gold": gold, "pred_top": pred, "issue": issue,
            "quality": quality, "margin": 0.5}


def _probe(rid, source="banking77", gold="a", state="where is my card"):
    return {"id": rid + "#probe", "source": source, "type": "choice", "state": state, "question": "Which?",
            "group": rid, "options": [{"key": k, "text": f"label {k}"} for k in "abcd"], "gold": gold,
            "meta": {"row_id": rid}}


def test_select_seeds_uses_clean_rows_for_confused_pairs():
    recs = [_rec(i, gold="a", pred="b") for i in range(10)]  # (a -> b) is the confused pair
    recs += [_rec(100 + i, gold="a") for i in range(20)]  # clean seeds with gold a
    recs += [_rec(200, gold="a", issue=True)]  # flagged rows are never seeds
    recs += [_rec(300 + i, "cfpb", gold="a", pred="b") for i in range(5)] + [_rec(400, "cfpb")]  # not a gen source
    seeds = select_seeds(recs, n_seeds=8, top_pairs=5)
    assert "cfpb" not in GEN_SOURCES and all(s["source"] in GEN_SOURCES for s in seeds)
    assert len(seeds) == 8 and all(s["row_id"].startswith("banking77/train/1") for s in seeds)
    assert all(s["confusable"] == "b" and s["n_variants"] in (6, 10) for s in seeds)


def test_generation_messages_and_parse():
    p = _probe("banking77/train/1")
    msgs, letters = generation_messages(p, "b", "rule text", n_flip=2, n_keep=2, n_hard=2, persona=0)
    assert letters["A"] == "a" and "CONFUSABLE: B) label b" in msgs[1]["content"]
    assert "<<<where is my card>>>" in msgs[1]["content"]
    raw = ('```json\n[{"text": "card never came", "intended_label": "A", "edit_type": "keep", "edit_summary": "x"},'
           '{"text": "", "intended_label": "B", "edit_type": "flip"},'
           '{"text": "how do I activate", "intended_label": "Z", "edit_type": "hard"},'
           '{"text": "card stuck at customs", "intended_label": "B", "edit_type": "flip"}]\n```')
    out = parse_generation(raw, letters)
    assert [(v["text"], v["intended"]) for v in out] == [("card never came", "a"), ("card stuck at customs", "b")]
    assert parse_generation("garbage", letters) == []


def test_to_item_builds_a_valid_generated_item():
    from mayaz.data.schema import validate_item
    p = _probe("banking77/train/1")
    v = {"text": "card stuck at customs", "intended": "b", "edit_type": "flip"}
    it = to_item(p, v, {"a": 0.1, "b": 0.8, "c": 0.05, "d": 0.05}, idx=3, model="m")
    assert it["gold"] == "b" and it["meta"]["gen"]["seed_row"] == "banking77/train/1"
    assert it["group"] == "banking77/train/1" and it["id"].startswith("gen/")
    other = max(v for k, v in it["target"].items() if k != "b")
    assert it["target"]["b"] - other >= 0.15 - 1e-9 and validate_item(it) == []


def test_verified_needs_blind_argmax_and_confidence():
    assert verified({"a": 0.7, "b": 0.3}, "a")
    assert not verified({"a": 0.55, "b": 0.45}, "a")
    assert not verified({"a": 0.2, "b": 0.8}, "a")


def test_leakage_flags_near_copies_of_protected_texts():
    protected = ["please tell me where my new card is right now", "totally unrelated sentence about cooking pasta"]
    flags = leakage_flags(["please tell me where my new card is right now thanks", "my card has not arrived yet"],
                          protected)
    assert flags == [True, False]


def test_cap_per_cell_limits_generated_share():
    gen = [{"source": "s", "gold": "a", "id": f"g{i}"} for i in range(10)]
    kept = cap_per_cell(gen, {("s", "a"): 12}, frac=0.25)
    assert len(kept) == 4  # 4 / (12 + 4) = 25%
    with pytest.raises(ValueError):
        cap_per_cell(gen, {}, frac=1.5)
