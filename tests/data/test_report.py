import math

import pytest

from mayaz.data.report import gold_is_longest, gold_position, normalized_entropy, rendered_length


def item(target, texts=None, gold=None):
    keys = list(target)
    texts = texts or {k: k for k in keys}
    return {"options": [{"key": k, "text": texts[k]} for k in keys], "target": target,
            "gold": gold or max(target, key=target.get)}


def test_normalized_entropy_bounds():
    assert normalized_entropy(item({"a": 0.5, "b": 0.5})) == pytest.approx(1.0)
    assert normalized_entropy(item({"a": 0.999, "b": 0.001})) < 0.02
    p = {"a": 0.7, "b": 0.2, "c": 0.1}
    expected = -sum(v * math.log(v) for v in p.values()) / math.log(3)
    assert normalized_entropy(item(p)) == pytest.approx(expected)


def test_gold_position_normalised():
    assert gold_position(item({"a": 0.9, "b": 0.05, "c": 0.05})) == 0.0
    assert gold_position(item({"b": 0.05, "c": 0.05, "a": 0.9})) == 1.0


def test_gold_is_longest():
    assert gold_is_longest(item({"a": 0.9, "b": 0.1}, {"a": "long text here", "b": "short"}))
    assert not gold_is_longest(item({"a": 0.9, "b": 0.1}, {"a": "x", "b": "longer"}))


def test_rendered_length_counts_markers_and_caps_options():
    count = len  # 1 token per character, for the test
    it = item({"a": 0.9, "b": 0.1}, {"a": "x" * 100, "b": "yy"})
    it.update(state="s" * 10, question="q" * 5)
    # CLS + state + SEP + question + SEP + per option (<OPT> + min(len, 48) + </OPT>)
    assert rendered_length(it, count, option_cap=48) == 1 + 10 + 1 + 5 + 1 + (2 + 48) + (2 + 2)
