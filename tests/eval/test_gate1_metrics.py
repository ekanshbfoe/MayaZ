"""mayaz.eval.gate1: primary errors and the paired group bootstrap."""
from mayaz.eval import gate1 as G


def _noul(i, gold, p_yes, slice_="paws", group=None, **meta):
    it = {"id": f"{slice_}/{i}", "benchmark": slice_, "group": group or str(i), "type": "noul", "gold": gold,
          "meta": meta}
    pred = {"probs": {"true": p_yes, "false": 1 - p_yes}, "choice": "true" if p_yes >= 0.5 else "false"}
    return it, pred


def _build(pairs):
    items = [it for it, _ in pairs]
    return items, {it["id"]: p for it, p in pairs}


def test_always_yes_has_balanced_accuracy_half():
    items, preds = _build([_noul(i, "true" if i % 2 else "false", 0.9) for i in range(20)])
    s = G.summarize(items, preds)["paws"]
    assert s["balanced_accuracy"] == 0.5 and s["yes_rate"] == 1.0 and abs(s["error"] - 0.5) < 1e-9


def test_recall_at_benign_pass():
    pairs = [_noul(i, "false", i / 100, "injection", wording=0) for i in range(100)]
    pairs += [_noul(100 + i, "true", 0.95 + i / 4000, "injection", wording=0) for i in range(100)]
    items, preds = _build(pairs)
    rows = G.join(items, preds)["injection"]
    assert G.recall_at_benign_pass(rows) > 0.9


def test_paired_bootstrap_detects_improvement():
    gold = ["true" if i % 2 else "false" for i in range(200)]
    a_items, a = _build([_noul(i, g, 0.9) for i, g in enumerate(gold)])
    _, b = _build([_noul(i, g, 0.9 if g == "true" else 0.1) for i, g in enumerate(gold)])
    r = G.paired_bootstrap(a_items, a, b, n=200)["paws"]
    assert r["delta"] < 0 and r["ci95"][1] < 0


def test_missing_prediction_raises():
    items, preds = _build([_noul(i, "true", 0.9) for i in range(3)])
    preds.pop(items[0]["id"])
    try:
        G.summarize(items, preds)
    except KeyError:
        return
    raise AssertionError("expected KeyError")


def test_order_flips_counted_per_group():
    pairs = []
    for o, ch in enumerate(["a", "a", "b"]):
        pairs.append(({"id": f"order/g/{o}", "benchmark": "order", "group": "g", "type": "choice", "gold": "a",
                       "meta": {}}, {"probs": {"a": 0.6, "b": 0.4}, "choice": ch}))
    items, preds = _build(pairs)
    assert G.summarize(items, preds)["order"]["error"] == 1.0
