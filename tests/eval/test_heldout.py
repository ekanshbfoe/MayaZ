"""M3.6: held-out evaluation helpers (test split + eval sets, run once with the user's approval)."""
from pathlib import Path

import numpy as np
import pytest
import torch

from mayaz.eval.heldout import as_item, permutation_flips, position_report, predict_items
from mayaz.model.decision import MayaZ
from mayaz.model.encoder import tiny_config
from mayaz.model.render import TextEncoder
from mayaz.train.data import make_examples
from mayaz.train.evaluate import predict
from tests.conftest import load_jsonl

FIX = Path(__file__).resolve().parents[1] / "fixtures" / "items.jsonl"


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(0)
    return MayaZ(tiny_config()).eval()


def test_as_item_targets():
    row = {"row_id": "s/test/1", "source": "s", "type": "choice", "state": "x", "question": "q?", "group": "g",
           "options": [{"key": "a", "text": "A"}, {"key": "b", "text": "B"}], "gold": "b"}
    it = as_item(row)
    assert it["id"] == "s/test/1" and it["target"] == {"a": 0.0, "b": 1.0} and it["meta"] == {}
    it = as_item({**row, "gold_dist": {"a": 0.3, "b": 0.7}})
    assert it["target"] == {"a": 0.3, "b": 0.7}
    item = load_jsonl(FIX)[0]
    assert as_item(item)["target"] == item["target"]


def test_position_report_counts_gold_index():
    items = [{"options": [{"key": k} for k in "abc"], "gold": g, "type": "choice"} for g in "abca"]
    probs = [np.array(p) for p in ([.8, .1, .1], [.1, .8, .1], [.8, .1, .1], [.1, .8, .1])]
    rep = position_report(items, probs, min_n=1)
    assert rep["by_position"]["0"] == {"n": 2, "accuracy": 0.5}
    assert rep["by_position"]["1"]["accuracy"] == 1.0 and rep["by_position"]["2"]["accuracy"] == 0.0
    assert rep["spread"] == 1.0


def test_predict_items_handles_long_option_lists(model):
    items = [as_item(x) for x in load_jsonl(FIX)[:4]]
    big = {**items[0], "id": "big", "options": [{"key": f"o{i}", "text": f"label number {i}"} for i in range(70)],
           "gold": "o5", "target": {f"o{i}": float(i == 5) for i in range(70)}}
    probs = predict_items(model, [*items, big], direct_max=64, chunk=32, keep=4)
    assert [len(p) for p in probs] == [len(x["options"]) for x in [*items, big]]
    assert all(np.isclose(p.sum(), 1.0, atol=1e-5) for p in probs)
    ex = make_examples(items, TextEncoder())
    for a, b in zip(probs[:4], predict(model, ex), strict=True):
        assert np.allclose(a, b, atol=1e-6)


def test_permutation_flips_are_zero_for_an_equivariant_model(model):
    items = [as_item(x) for x in load_jsonl(FIX)[:8]]
    base = predict_items(model, items)
    rep = permutation_flips(model, items, base, seeds=(1, 2))
    assert rep["flip_rate"] == 0.0 and rep["max_abs_dp"] < 1e-4
