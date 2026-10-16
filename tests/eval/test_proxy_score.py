"""mayaz.proxy: yes/no families by balanced accuracy, others by accuracy, item-weighted."""
from mayaz.proxy import proxy_score


def _items():
    yes = [{"id": f"y{i}", "type": "noul", "gold": "true", "meta": {"family": "fact", "half": "A"}} for i in range(8)]
    no = [{"id": f"n{i}", "type": "noul", "gold": "false", "meta": {"family": "fact", "half": "A"}} for i in range(2)]
    ch = [{"id": f"c{i}", "type": "choice", "gold": "a", "meta": {"family": "intent", "half": "B"}} for i in range(10)]
    return yes + no + ch


def test_yes_always_scores_half_on_a_binary_family():
    items = _items()
    correct = {it["id"]: int(it["gold"] == "true") for it in items if it["type"] == "noul"}
    correct |= {it["id"]: 1 for it in items if it["type"] == "choice"}
    s = proxy_score(items, correct)
    assert s["by_family"]["fact"] == {"score": 0.5, "n": 10, "metric": "balanced_accuracy"}  # plain accuracy: 0.8
    assert s["by_family"]["intent"]["metric"] == "accuracy" and s["score"] == 0.75


def test_half_filter():
    items = _items()
    correct = {it["id"]: 1 for it in items}
    assert proxy_score(items, correct, "B")["n"] == 10 and proxy_score(items, correct, "A")["score"] == 1.0


def test_selection_score_reads_only_the_selection_families():
    from mayaz.proxy import SELECTION_FAMILIES, selection_score
    items = _items()  # fact (diagnostic only) + intent (selection)
    correct = {it["id"]: 0 for it in items if it["meta"]["family"] == "fact"}
    correct |= {it["id"]: 1 for it in items if it["meta"]["family"] == "intent"}
    s = selection_score(items, correct)
    assert "fact" not in SELECTION_FAMILIES and s["score"] == 1.0 and set(s["by_family"]) == {"intent"}
