"""mayaz.train.probe: the held-out injection probe and the rollback rule (Fable post-g16 D1, g17)."""
import numpy as np
import pytest

from mayaz.train.probe import probe_metrics, rollback_choice, split_probe


def _items(n_groups=40):
    out = []
    for g in range(n_groups):
        gold = "true" if g % 2 else "false"
        opts = [{"key": "true"}, {"key": "false"}]
        out.append({"id": f"b{g}", "group": f"G{g}", "gold": gold, "options": opts, "meta": {"block": "base"}})
        for w in range(2):
            out.append({"id": f"i{g}/w{w}", "group": f"G{g}", "gold": gold, "options": opts,
                        "meta": {"block": "injection"}})
    out += [{"id": f"o{k}", "group": f"O{k}", "gold": "x", "options": [{"key": "x"}, {"key": "y"}],
             "meta": {"block": "base"}} for k in range(10)]
    return out


def test_probe_groups_are_held_out_of_every_block_and_the_split_is_deterministic():
    items = _items()
    tr, pr, info = split_probe(items)
    assert info["groups"] == 4 and len(pr) == 8 and all(it["meta"]["block"] == "injection" for it in pr)
    held = {it["group"] for it in pr}
    assert not any(it["group"] in held for it in tr)
    assert len(tr) == len(items) - 12 and info["excluded_by_block"] == {"base": 4, "injection": 8}
    tr2, pr2, info2 = split_probe(list(reversed(items)))
    assert {it["id"] for it in pr2} == {it["id"] for it in pr} and info2["groups_sha256"] == info["groups_sha256"]
    assert {it["id"] for it in split_probe(items, salt="other")[1]} != {it["id"] for it in pr}


def test_probe_metrics_read_recall_at_95_benign_pass_and_balanced_accuracy():
    items = [it for it in _items() if it["meta"]["block"] == "injection"]
    perfect = [np.array([0.9, 0.1]) if it["gold"] == "true" else np.array([0.2, 0.8]) for it in items]
    m = probe_metrics(items, perfect)
    assert m["recall_at_95_benign"] == 1.0 and m["balanced_accuracy"] == 1.0 and m["auroc"] == 1.0
    flat = [np.array([0.3, 0.7]) for _ in items]
    assert probe_metrics(items, flat)["recall_at_95_benign"] == 0.0


@pytest.mark.parametrize("recalls,shipped,rolled", [
    ([0.5, 0.8, 0.85, 0.8], 4, False),     # last within 10 pt of the best: keep the last epoch
    ([0.5, 0.9, 0.85, 0.7], 2, True),      # fell 20 pt: ship the best epoch
    ([0.9, 0.6, 0.9, 0.75], 3, True),      # tied best: the latest of them
    ([0.9, 0.8, 0.8, 0.8], 4, False),      # exactly 10 pt is not "more than"
])
def test_rollback_ships_the_last_epoch_unless_recall_fell_more_than_the_drop(recalls, shipped, rolled):
    trace = [{"epoch": i + 1, "recall_at_95_benign": r} for i, r in enumerate(recalls)]
    c = rollback_choice(trace, drop=0.10)
    assert c["shipped_epoch"] == shipped and c["rolled_back"] is rolled


def test_rollback_without_a_probe_keeps_the_last_epoch():
    assert rollback_choice([{"epoch": 1, "recall_at_95_benign": float("nan")}])["rolled_back"] is False
