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


def _yes_share_per_step(plan, labels, tpl="paws"):
    out = []
    for step in plan:
        ids = [i for mb in step for i in mb if labels[i] and labels[i].startswith(tpl)]
        if ids:
            out.append(sum(labels[i].endswith("|true") for i in ids) / len(ids))
    return out


def test_balance_spreads_yes_and_no_evenly_through_the_epoch():
    from mayaz.train.data import plan_epoch
    n = 400
    # clustered input: all "true" items first, a skewed order the seeded permutation alone leaves lumpy per step
    labels = ["paws|true" if i < 200 else "paws|false" for i in range(n)]
    lengths = [20] * n
    plan = plan_epoch(lengths, 32, 10**6, seed=0, epoch=1, balance=labels)
    shares = _yes_share_per_step(plan, labels)
    assert max(abs(s - 0.5) for s in shares) <= 0.07  # every step close to the template's overall 50%
    flat = sorted(i for st in plan for mb in st for i in mb)
    assert flat == list(range(n))  # same items, each once
    assert plan == plan_epoch(lengths, 32, 10**6, seed=0, epoch=1, balance=labels)  # deterministic


def test_balance_none_is_the_previous_plan():
    from mayaz.train.data import plan_epoch
    lengths = list(range(10, 60))
    assert plan_epoch(lengths, 8, 400, seed=3, epoch=2) == plan_epoch(lengths, 8, 400, seed=3, epoch=2, balance=None)


def test_balance_keeps_units_whole():
    from mayaz.train.data import plan_epoch
    units = [[2 * u, 2 * u + 1] for u in range(100)]
    labels = ["inj|true" if u < 70 else "inj|false" for u in range(100) for _ in range(2)]
    plan = plan_epoch([10] * 200, 16, 10**6, seed=1, epoch=1, units=units, balance=labels)
    where = {i: s for s, st in enumerate(plan) for mb in st for i in mb}
    assert all(where[2 * u] == where[2 * u + 1] for u in range(100))
    shares = _yes_share_per_step(plan, labels, "inj")
    assert max(abs(s - 0.7) for s in shares) <= 0.15
