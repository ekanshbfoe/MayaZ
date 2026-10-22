"""scripts/run_v2_candidates.py: Step-0 model construction and the head/data seed split (R6, greedy soups)."""
import importlib.util
from pathlib import Path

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


def test_injection_probe_records_every_epoch_and_rollback_restores_the_best_epoch():
    import json

    from mayaz.model.render import TextEncoder
    from mayaz.train.data import make_examples
    items = [json.loads(x) for x in open(ROOT / "tests/fixtures/items.jsonl")]
    items = [it for it in items if it["type"] == "noul"][:12]
    torch.manual_seed(0)
    model = RC.build_model({"seed": 0}, "tiny")
    ex = make_examples(items, TextEncoder())
    seen = {}

    def fake_metrics(its, probs):  # epoch 2 is the best; epoch 3 falls 30 pt
        e = len(seen) + 1
        seen[e] = {k: v.clone() for k, v in model.state_dict().items()}
        return {"recall_at_95_benign": {1: .5, 2: .9, 3: .6}[e], "balanced_accuracy": .5, "auroc": .5, "n": len(its)}

    RC.probe_metrics, orig = fake_metrics, RC.probe_metrics
    try:
        p = RC.InjectionProbe({"rule": "rollback", "drop": 0.10}, items, ex, "cpu", False, log=lambda m: None)
        for e in (1, 2, 3):
            with torch.no_grad():
                next(model.parameters()).add_(1.0)
            p(e, model)
        out = p.finish(model)
    finally:
        RC.probe_metrics = orig
    assert [t["epoch"] for t in out["trace"]] == [1, 2, 3]
    assert out["rolled_back"] and out["shipped_epoch"] == 2
    assert _same(model.state_dict(), seen[2])


def test_probe_rule_none_never_changes_the_weights():
    model = RC.build_model({"seed": 0}, "tiny")
    before = {k: v.clone() for k, v in model.state_dict().items()}
    p = RC.InjectionProbe({"rule": "none"}, [], [], "cpu", False)
    p(1, model)
    assert p.finish(model) == {"rule": "none", "trace": []} and _same(before, model.state_dict())
