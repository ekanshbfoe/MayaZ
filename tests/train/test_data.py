"""M3.1: training examples, step/micro-batch planning, collation with targets."""
import numpy as np
import pytest

from mayaz.model.render import TextEncoder
from mayaz.train.data import Example, make_examples, plan_epoch, to_batch
from tests.conftest import load_jsonl


@pytest.fixture(scope="module")
def examples(fixtures_dir=None):
    from pathlib import Path
    items = load_jsonl(Path(__file__).resolve().parents[1] / "fixtures" / "items.jsonl")
    return make_examples(items, TextEncoder())


def test_examples_follow_option_order(examples):
    for ex in examples:
        it = ex.item
        assert [o["key"] for o in it["options"]] == ex.keys
        assert np.allclose(ex.target, [it["target"][k] for k in ex.keys])
        assert ex.keys[ex.gold] == it["gold"]
        assert abs(ex.target.sum() - 1) < 1e-3


def test_plan_covers_every_example_once_per_epoch(examples):
    n = len(examples)
    lengths = [len(e.rendered.input_ids) for e in examples]
    steps = plan_epoch(lengths, step_samples=8, token_budget=2000, seed=0, epoch=0)
    flat = [i for step in steps for mb in step for i in mb]
    assert sorted(flat) == list(range(n))
    assert all(sum(len(mb) for mb in step) == 8 for step in steps[:-1])
    for step in steps:
        for mb in step:
            assert len(mb) * max(lengths[i] for i in mb) <= 2000 or len(mb) == 1


def test_plan_is_seeded_and_reshuffled_per_epoch(examples):
    lengths = [len(e.rendered.input_ids) for e in examples]
    a = plan_epoch(lengths, 8, 2000, seed=0, epoch=0)
    assert a == plan_epoch(lengths, 8, 2000, seed=0, epoch=0)
    assert a != plan_epoch(lengths, 8, 2000, seed=0, epoch=1)


def test_to_batch_pads_targets(examples):
    exs = [e for e in examples if len(e.keys) in (2, 4)][:2]
    b = to_batch(exs)
    K = max(len(e.keys) for e in exs)
    assert b["target"].shape == (2, K)
    for i, e in enumerate(exs):
        k = len(e.keys)
        assert np.allclose(b["target"][i, :k].numpy(), e.target)
        assert (b["target"][i, k:] == 0).all()
        assert b["opt_mask"][i].sum() == k
    assert set(b) >= {"input_ids", "position_ids", "segment_ids", "q_mask", "opt_start", "opt_end", "opt_mask"}


def test_example_is_dataclass():
    assert Example.__dataclass_fields__.keys() >= {"item", "rendered", "keys", "target", "gold"}


def test_examples_carry_item_weight_and_generated_flag():
    from pathlib import Path
    items = load_jsonl(Path(__file__).resolve().parents[1] / "fixtures" / "items.jsonl")[:3]
    items[1] = dict(items[1], meta=dict(items[1]["meta"], weight=0.5))
    items[2] = dict(items[2], meta=dict(items[2]["meta"], gen={"seed_row": "x"}))
    exs = make_examples(items, TextEncoder())
    assert [e.weight for e in exs] == [1.0, 0.5, 1.0]
    assert [e.generated for e in exs] == [False, False, True]
    b = to_batch(exs)
    assert b["weight"].tolist() == [1.0, 0.5, 1.0] and b["generated"].tolist() == [False, False, True]
