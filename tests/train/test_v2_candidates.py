"""scripts/run_v2_candidates.py: Step-0 model construction and the head/data seed split (R6, greedy soups)."""
import importlib.util
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("run_v2_candidates", ROOT / "scripts" / "run_v2_candidates.py")
RC = importlib.util.module_from_spec(spec)
spec.loader.exec_module(RC)


def _head(m):
    return {k: v.clone() for k, v in m.state_dict().items() if not k.startswith("encoder.")}


def _same(a, b):
    return all(torch.equal(a[k], b[k]) for k in a)


def test_shared_head_seed_gives_identical_heads_across_data_seeds():
    a = RC.build_model({"seed": 0, "head_seed": 7}, "tiny")
    b = RC.build_model({"seed": 3, "head_seed": 7}, "tiny")
    assert _same(_head(a), _head(b))


def test_different_head_seeds_give_different_heads():
    a = RC.build_model({"seed": 0, "head_seed": 7}, "tiny")
    b = RC.build_model({"seed": 0, "head_seed": 8}, "tiny")
    assert not _same(_head(a), _head(b))


def test_without_head_seed_the_legacy_init_is_unchanged():
    torch.manual_seed(5)
    from mayaz.model.decision import MayaZ
    from mayaz.model.encoder import tiny_config
    legacy = MayaZ(tiny_config())
    new = RC.build_model({"seed": 5}, "tiny")
    assert _same(legacy.state_dict(), new.state_dict())


def test_runner_refuses_training_items_from_eval_only_sources(tmp_path):
    import pytest
    items = [{"id": "x", "source": "sst5", "type": "score"}]  # eval-only, non-commercial
    with pytest.raises(ValueError, match="sst5"):
        RC.run_one({"cid": "c"}, items, [], "tiny", tmp_path, "cpu", True)


def test_item_cap_is_50k_unless_a_dated_engineer_override_raises_it():
    import pytest
    assert RC.item_cap({"cid": "c"}) == 50_000
    assert RC.item_cap({"cid": "c", "cap_override": {"max_items": 52_000, "decided": "2026-10-19",
                                                     "by": "engineer"}}) == 52_000
    for bad in ({"max_items": 52_000, "by": "engineer"}, {"max_items": 52_000, "decided": "x", "by": "auto"},
                {"max_items": 40_000, "decided": "x", "by": "engineer"}):
        with pytest.raises(ValueError, match="cap_override"):
            RC.item_cap({"cid": "c", "cap_override": bad})


def test_epoch_trace_records_blocks_and_calib_dev_every_epoch_and_never_changes_the_weights():
    import json

    from mayaz.model.render import TextEncoder
    from mayaz.train.data import make_examples
    items = [json.loads(x) for x in open(ROOT / "tests/fixtures/items.jsonl")]
    paws = [{**it, "meta": {"block": "paws"}} for it in items if it["type"] == "noul"]
    torch.manual_seed(0)
    model = RC.build_model({"seed": 0}, "tiny")
    before = {k: v.clone() for k, v in model.state_dict().items()}
    tok = TextEncoder()
    t = RC.EpochTrace({"paws": (paws, make_examples(paws, tok))}, make_examples(items[:6], tok), "cpu", False,
                      log=lambda m: None)
    for e in (1, 2):
        t(e, model)
    out = t.finish()
    assert [r["epoch"] for r in out["trace"]] == [1, 2] and out["blocks"] == ["paws"]
    assert out["trace"][0]["paws"]["n"] == len(paws) and 0 <= out["trace"][0]["paws"]["accuracy"] <= 1
    assert set(out["trace"][0]["calib_dev"]) == {"accuracy", "by_type"}
    assert model.training and _same(before, model.state_dict())


def test_runner_refuses_the_abandoned_probe_key(tmp_path):
    with pytest.raises(ValueError, match="abandoned"):
        RC.run_one({"cid": "c", "probe": {"frac": 0.1, "rule": "rollback"}}, [], [], "tiny", tmp_path, "cpu", True)


def test_runner_admits_the_tier_mandate_sources_only_at_that_tier(monkeypatch):
    # the 32M mandate (engineer 2026-10-30) admits ANLI / MNLI for 32M training; the mix builder checked them with
    # that allow-list, and the runner must use the same one, or the g32-2 mix is refused at the start of training
    from mayaz.data.sources import MANDATE_32M_ALLOW
    monkeypatch.setattr(RC, "TIER", "mayaz-32m")
    assert RC.mandate_allow() == MANDATE_32M_ALLOW
    monkeypatch.setattr(RC, "TIER", "mayaz-17m")
    assert RC.mandate_allow() == frozenset()
