"""V2.4: open-weight teacher prompts (candidate sets, letter mapping, logprob → distribution, judge parsing)."""
import math

import pytest

from mayaz.data.sources import SOURCES
from mayaz.relabel.prompts import (
    CONVENTIONS,
    LETTERS,
    candidates,
    dist_from_logprobs,
    judge_messages,
    parse_judge,
    score_messages,
)


def _row(n=5, source="banking77", type_="choice"):
    return {"row_id": f"{source}/train/1", "source": source, "type": type_, "state": "my card hasn't arrived",
            "question": "Which banking request does this customer message express?",
            "options": [{"key": f"k{i}", "text": f"label {i}"} for i in range(n)], "gold": "k2"}


def test_every_training_source_has_a_convention():
    assert {s for s, spec in SOURCES.items() if spec.use == "train"} - {"typed_decisions"} <= set(CONVENTIONS)


def test_candidates_keep_all_small_sets_and_cap_large_ones_with_gold_and_top_scores():
    assert candidates(_row(5), None, None) == [f"k{i}" for i in range(5)]
    r = _row(77)
    student = {"k70": 0.5, "k71": 0.3}
    kev = {"k10": 0.9}
    c = candidates(r, student, kev, k=20)
    assert len(c) == 20 and {"k2", "k70", "k71", "k10"} <= set(c)
    assert c == [o["key"] for o in r["options"] if o["key"] in set(c)]  # original option order is kept


def test_score_messages_map_letters_and_reverse_order():
    r = _row(4)
    msgs, fwd = score_messages(r, ["k0", "k1", "k2", "k3"], reverse=False)
    _, rev = score_messages(r, ["k0", "k1", "k2", "k3"], reverse=True)
    assert fwd == {"A": "k0", "B": "k1", "C": "k2", "D": "k3"} and rev["A"] == "k3"
    assert [m["role"] for m in msgs] == ["user"]  # one user turn (a system turn made Qwen3 anchor on letter A)
    body = msgs[0]["content"]
    assert "A) label 0" in body and "<<<my card hasn't arrived>>>" in body
    assert body.index("INPUT:") < body.index("OPTIONS:")  # input before options
    assert "k2" not in body  # blind: the gold key is never shown in pass A


def test_score_messages_add_ordinal_and_multilabel_guidance():
    amazon = _row(5, "amazon_reviews", "score")
    go = _row(28, "go_emotions")
    assert "ORDINAL" in score_messages(amazon, [o["key"] for o in amazon["options"]], False)[0][0]["content"]
    assert "SEVERAL" in score_messages(go, ["k0", "k1"], False)[0][0]["content"]


def test_dist_from_logprobs_normalises_over_candidate_letters():
    lp = {" A": math.log(0.6), "B": math.log(0.2), " C": math.log(0.1), " the": math.log(0.1)}
    d = dist_from_logprobs(lp, {"A": "x", "B": "y", "C": "z", "D": "w"})
    assert set(d["probs"]) == {"x", "y", "z", "w"}
    assert abs(sum(d["probs"].values()) - 1) < 1e-9
    assert d["probs"]["x"] > d["probs"]["y"] > d["probs"]["z"] > d["probs"]["w"] > 0
    assert abs(d["coverage"] - 0.9) < 1e-9


def test_judge_messages_show_gold_and_parse_validates_enums():
    r = _row(4)
    msgs, m = judge_messages(r, ["k0", "k1", "k2", "k3"])
    assert "GOLD: C) label 2" in msgs[0]["content"] and len(msgs) == 1
    ok = parse_judge('noise {"gold_defensible": "no", "ambiguity": "mild", "gold_issue": "wrong_label", '
                     '"decision_rule": "a rule"} trailing')
    assert ok["gold_defensible"] == "no" and ok["gold_issue"] == "wrong_label"
    with pytest.raises(ValueError):
        parse_judge('{"gold_defensible": "maybe", "ambiguity": "none", "gold_issue": "none", "decision_rule": ""}')
    with pytest.raises(ValueError):
        parse_judge("no json here")


def test_letters_cover_the_candidate_cap():
    assert len(LETTERS) == 20
