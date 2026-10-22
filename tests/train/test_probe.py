"""mayaz.train.probe: the per-epoch training trace (Fable post-g17 section 4, g18); nothing is held out."""
import numpy as np

from mayaz.train.probe import probe_metrics, trace_blocks


def _items(n_groups=40):
    out = []
    for g in range(n_groups):
        gold = "true" if g % 2 else "false"
        opts = [{"key": "true"}, {"key": "false"}]
        out.append({"id": f"b{g}", "group": f"G{g}", "gold": gold, "options": opts, "meta": {"block": "base"}})
        for w in range(2):
            out.append({"id": f"i{g}/w{w}", "group": f"G{g}", "gold": gold, "options": opts,
                        "meta": {"block": "injection"}})
        out.append({"id": f"p{g}", "group": f"P{g}", "gold": gold, "options": opts, "meta": {"block": "paws"}})
    return out


def test_trace_blocks_take_every_item_of_each_block_and_leave_the_training_set_alone():
    items = _items()
    before = [it["id"] for it in items]
    b = trace_blocks(items)
    assert sorted(b) == ["injection", "paws"]  # a block the file lacks is left out
    assert len(b["injection"]) == 80 and len(b["paws"]) == 40
    assert [it["id"] for it in items] == before
    assert {k: len(v) for k, v in trace_blocks(items, cap=5).items()} == {"injection": 5, "paws": 5}


def test_probe_metrics_read_recall_at_95_benign_pass_and_balanced_accuracy():
    items = [it for it in _items() if it["meta"]["block"] == "injection"]
    perfect = [np.array([0.9, 0.1]) if it["gold"] == "true" else np.array([0.2, 0.8]) for it in items]
    m = probe_metrics(items, perfect)
    assert m["recall_at_95_benign"] == 1.0 and m["balanced_accuracy"] == 1.0 and m["auroc"] == 1.0
    flat = [np.array([0.3, 0.7]) for _ in items]
    assert probe_metrics(items, flat)["recall_at_95_benign"] == 0.0
