import copy

import pytest

from mayaz.data.schema import validate_item


def good():
    return {
        "id": "banking77-000001-a", "source": "banking77", "group": "banking77/train/1", "type": "choice",
        "state": "I am still waiting on my card?", "question": "What is the customer's intent?",
        "options": [{"key": "card_arrival", "text": "card arrival"},
                    {"key": "card_linking", "text": "card linking"},
                    {"key": "top_up_failed", "text": "top up failed"}],
        "target": {"card_arrival": 0.8, "card_linking": 0.15, "top_up_failed": 0.05},
        "gold": "card_arrival", "hard_negatives": ["card_linking"],
        "meta": {"n_options": 3, "bucket": "3-5", "label_source": "teacher", "disputed": False},
    }


def test_good_item_has_no_errors():
    assert validate_item(good()) == []


def mutate(fn):
    x = copy.deepcopy(good())
    fn(x)
    return validate_item(x)


BAD = {
    "missing key": lambda x: x.pop("question"),
    "unknown type": lambda x: x.update(type="rank"),
    "target keys != option keys": lambda x: x["target"].pop("top_up_failed"),
    "sum != 1": lambda x: x["target"].update(card_arrival=0.5),
    "zero prob": lambda x: x["target"].update(card_arrival=0.85, top_up_failed=0.0),
    "gold not argmax": lambda x: x.update(gold="card_linking", hard_negatives=[]),
    "gold in hard negatives": lambda x: x.update(hard_negatives=["card_arrival"]),
    "hard negative not an option": lambda x: x.update(hard_negatives=["lost_card"]),
    "duplicate option keys": lambda x: x["options"].append({"key": "card_arrival", "text": "again"}),
    "too few options": lambda x: x.update(options=x["options"][:1]),
    "empty option text": lambda x: x["options"][1].update(text=" "),
    "n_options mismatch": lambda x: x["meta"].update(n_options=4),
    "bucket mismatch": lambda x: x["meta"].update(bucket="2"),
    "empty state": lambda x: x.update(state=""),
    "reserved token in text": lambda x: x.update(state="hi <OPT> there"),
}


@pytest.mark.parametrize("name", list(BAD))
def test_bad_items_are_rejected(name):
    assert mutate(BAD[name]), f"validator accepted: {name}"


def test_too_many_options_rejected():
    x = good()
    x["options"] = [{"key": f"k{i}", "text": f"t{i}"} for i in range(65)]
    x["target"] = {f"k{i}": 1 / 65 for i in range(65)}
    x["gold"], x["hard_negatives"] = "k0", []
    x["meta"].update(n_options=65, bucket="21+")
    assert validate_item(x)


def test_score_gold_may_be_any_level_but_must_be_argmax():
    x = good()
    x.update(type="score", options=[{"key": str(i), "text": f"level text {i}"} for i in range(3)],
             target={"0": 0.2, "1": 0.5, "2": 0.3}, gold="1", hard_negatives=[])
    assert validate_item(x) == []
