"""V2-vs-Laya: the MayaZ item -> Laya question mapping and the answer parse (scripts/laya_predict.py)."""
import importlib.util
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location(
    "laya_predict", Path(__file__).resolve().parents[2] / "scripts" / "laya_predict.py")
lp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(lp)


def _item(t, opts, **kw):
    return {"id": "x/1", "type": t, "state": "s", "question": "q?", "options": opts, **kw}


def test_noul_maps_to_instructions_only_and_p_true():
    it = _item("noul", [{"key": "false", "text": "No."}, {"key": "true", "text": "Yes."}])
    assert lp.to_question(it) == {"type": "noul", "instructions": "q?"}
    assert lp.to_probs(it, {"type": "noul", "noul": 0.8}) == pytest.approx({"true": 0.8, "false": 0.2})


def test_choice_keeps_keys_order_and_descriptions():
    it = _item("choice", [{"key": "b", "description": "Bee"}, {"key": "a", "text": "Ay"}])
    q = lp.to_question(it)
    assert list(q["criteria"]) == ["b", "a"] and q["criteria"] == {"b": "Bee", "a": "Ay"}
    p = lp.to_probs(it, {"type": "choice", "probabilities": {"a": 0.3, "b": 0.7}})
    assert p == pytest.approx({"b": 0.7, "a": 0.3})


def test_score_levels_map_back_by_index():
    it = _item("score", [{"key": "low", "text": "Low"}, {"key": "mid", "text": "Mid"}, {"key": "high", "text": "Hi"}])
    assert lp.to_question(it)["criteria"] == ["Low", "Mid", "Hi"]
    p = lp.to_probs(it, {"type": "score", "probabilities": {"0": 0.1, "1": 0.2, "2": 0.7}})
    assert p == pytest.approx({"low": 0.1, "mid": 0.2, "high": 0.7})


def test_mistyped_or_failed_answer_scores_at_chance_and_is_counted():
    it = _item("choice", [{"key": "a", "text": "A"}, {"key": "b", "text": "B"}])

    class Broken:
        def predict(self, state, questions):
            raise ValueError("question 'decision' options exceed head_max_len=192")

    class Wrong:
        def predict(self, state, questions):
            return {"answers": {"decision": {"type": "noul", "noul": 0.9}}}

    for agent in (Broken(), Wrong()):
        r = lp.score_item(agent, it)
        assert "error" in r and r["choice"] is None and r["probs"] == {"a": 0.5, "b": 0.5}


def test_score_item_passes_state_and_question_unchanged():
    it = _item("choice", [{"key": "a", "text": "A"}, {"key": "b", "text": "B"}], state={"user": "hi"})
    seen = {}

    class Agent:
        def predict(self, state, questions):
            seen.update(state=state, q=questions)
            return {"answers": {"decision": {"type": "choice", "probabilities": {"a": 0.2, "b": 0.8}}},
                    "usage": {"input_tokens": 12}}

    r = lp.score_item(Agent(), it)
    assert seen["state"] == {"user": "hi"} and seen["q"]["decision"]["criteria"] == {"a": "A", "b": "B"}
    assert r["choice"] == "b" and r["tokens"] == 12 and "error" not in r


def test_shards_partition_and_sealed_paths_raise(tmp_path):
    ids = [f"i/{n}" for n in range(200)]
    shards = [[i for i in ids if lp.bucket_of(i, 4) == s] for s in range(4)]
    assert sorted(sum(shards, [])) == sorted(ids) and all(shards)
    sealed = tmp_path / "sealed"
    sealed.mkdir()
    (sealed / "paws.jsonl").write_text("{}\n")
    with pytest.raises(PermissionError):
        lp.load_items([str(sealed)])


def test_bare_options_reach_laya_as_the_english_words_mayaz_renders():
    it = _item("choice", [{"key": "card_arrival", "description": None}, {"key": "getSpareCard", "description": ""},
                          {"key": "other", "description": "None of these."}])
    q = lp.to_question(it)
    assert q["criteria"] == {"card arrival": None, "get spare card": None, "other": "None of these."}
    p = lp.to_probs(it, {"type": "choice", "probabilities": {"card arrival": 0.6, "get spare card": 0.3,
                                                             "other": 0.1}})
    assert p == pytest.approx({"card_arrival": 0.6, "getSpareCard": 0.3, "other": 0.1})
    assert lp.has_bare_option(it) and not lp.has_bare_option(_item("choice", [{"key": "a", "text": "A"}] * 2))


def test_a_label_colliding_with_another_key_keeps_the_raw_key():
    it = _item("choice", [{"key": "card_arrival", "description": None}, {"key": "card arrival", "description": "x"}])
    assert list(lp.to_question(it)["criteria"]) == ["card_arrival", "card arrival"]


def test_bare_score_levels_are_labelled_in_words():
    it = _item("score", [{"key": "very_low", "description": None}, {"key": "high", "text": "High"}])
    assert lp.to_question(it)["criteria"] == ["very low", "High"]
