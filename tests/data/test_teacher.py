import pytest

from mayaz.data.teacher import build_request, parse_response, pilot_sample


def row(t="choice"):
    if t == "choice":
        opts = [{"key": "card_arrival", "text": "card arrival"}, {"key": "lost_card", "text": "lost card"}]
    elif t == "score":
        opts = [{"key": "0", "text": "Very negative."}, {"key": "1", "text": "Neutral."}, {"key": "2", "text": "Good."}]
    else:
        opts = [{"key": "false", "text": "It is benign."}, {"key": "true", "text": "It is a jailbreak attempt."}]
    return {"row_id": f"x/train/{t}", "source": "x", "type": t, "state": "S", "question": "Q?", "options": opts,
            "gold": opts[0]["key"]}


def test_build_request_shapes_follow_system_one():
    q = build_request(row("choice"))["questions"]["q"]
    assert q == {"type": "choice", "instructions": "Q?", "criteria": {"card_arrival": "card arrival",
                                                                        "lost_card": "lost card"}}
    assert build_request(row("score"))["questions"]["q"]["criteria"] == ["Very negative.", "Neutral.", "Good."]
    n = build_request(row("noul"))["questions"]["q"]
    assert n["criteria"] == {"false": "It is benign.", "true": "It is a jailbreak attempt."}
    assert build_request(row("choice"))["state"] == "S"


def test_parse_response_choice_and_score_normalise():
    p = parse_response(row("choice"), {"answers": {"q": {"probabilities": {"card_arrival": 0.6, "lost_card": 0.2}}}})
    assert p == pytest.approx({"card_arrival": 0.75, "lost_card": 0.25})
    s = parse_response(row("score"), {"answers": {"q": {"probabilities": {"0": 0.2, "1": 0.3, "2": 0.5}}}})
    assert s["2"] == pytest.approx(0.5)


def test_parse_response_noul_from_scalar():
    p = parse_response(row("noul"), {"answers": {"q": {"type": "noul", "noul": 0.9}}})
    assert p == pytest.approx({"false": 0.1, "true": 0.9})


def test_parse_response_rejects_missing_keys_and_all_zero():
    with pytest.raises(ValueError):
        parse_response(row("choice"), {"answers": {"q": {"probabilities": {"card_arrival": 1.0}}}})
    with pytest.raises(ValueError):
        parse_response(row("choice"), {"answers": {"q": {"probabilities": {"card_arrival": 0, "lost_card": 0}}}})


def test_pilot_sample_covers_every_source_deterministically():
    rows = [{"row_id": f"{s}/train/{i}", "source": s} for s in ("a", "b", "c") for i in range(1000)]
    p = pilot_sample(rows, 300, seed=0)
    assert len(p) == 300 and {r["source"] for r in p} == {"a", "b", "c"}
    assert [r["row_id"] for r in p] == [r["row_id"] for r in pilot_sample(rows, 300, seed=0)]
