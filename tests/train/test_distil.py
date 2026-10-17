"""Family step 3: distillation targets (α·v1 target + (1−α)·softmax(teacher logits / τ), gold kept argmax)."""
import json

import numpy as np
import pytest

from mayaz.train.distil import MARGIN, distil_items, kd_target


def item(target, gold="b", iid="x#0"):
    return {"id": iid, "gold": gold, "options": [{"key": k, "text": k} for k in target], "target": target,
            "meta": {}}


def test_kd_target_is_a_distribution_with_gold_on_top():
    t = kd_target(np.array([0.1, 0.8, 0.1]), np.array([3.0, 1.0, 0.0]), gold=1, alpha=0.5, tau=2.0)
    assert t.sum() == pytest.approx(1.0) and t.min() >= 0
    assert t.argmax() == 1 and t[1] - np.sort(t)[-2] >= MARGIN - 1e-9


def test_alpha_one_reproduces_the_v1_target():
    v1 = np.array([0.2, 0.7, 0.1])
    assert kd_target(v1, np.array([5.0, -2.0, 0.0]), gold=1, alpha=1.0, tau=2.0) == pytest.approx(v1)


def test_large_tau_flattens_the_teacher_term():
    v1 = np.array([0.0, 1.0, 0.0])
    t = kd_target(v1, np.array([9.0, 0.0, -9.0]), gold=1, alpha=0.5, tau=1e6)
    assert t == pytest.approx(0.5 * v1 + 0.5 / 3, abs=1e-5)


def test_teacher_agreeing_with_gold_sharpens_less_than_onehot():
    t = kd_target(np.array([0.0, 1.0, 0.0]), np.array([0.0, 4.0, 2.0]), gold=1, alpha=0.5, tau=2.0)
    assert 0.5 < t[1] < 1.0 and t[2] > t[0]  # dark knowledge: the teacher's runner-up keeps more mass


def test_distil_items_retargets_by_id_and_keeps_option_order():
    items = [item({"a": 0.1, "b": 0.8, "c": 0.1}), item({"a": 0.0, "b": 1.0, "c": 0.0}, iid="y#0")]
    logits = {"x#0": {"keys": ["c", "a", "b"], "logits": [0.0, 2.0, 1.0]}}
    out, stats = distil_items(items, logits, alpha=0.5, tau=1.0)
    assert [o["key"] for o in out[0]["options"]] == ["a", "b", "c"]
    assert sum(out[0]["target"].values()) == pytest.approx(1.0) and out[0]["meta"]["kd"] == {"alpha": 0.5, "tau": 1.0}
    assert out[1] == items[1] and stats == {"retargeted": 1, "missing_teacher": 1}
    assert json.dumps(out)  # plain JSON-serialisable floats


def test_distil_items_rejects_mismatched_option_sets():
    with pytest.raises(ValueError, match="option keys"):
        distil_items([item({"a": 0.5, "b": 0.5})], {"x#0": {"keys": ["a", "z"], "logits": [0.0, 1.0]}}, 0.5, 2.0)


def test_kd_target_margin_keeps_gold_on_top_by_m():
    """Phase 1b gold anchor: onehot(gold) blended with a teacher that prefers another option, margin 0.3."""
    t = kd_target(np.array([1.0, 0.0]), np.array([0.0, 3.0]), gold=0, alpha=0.2, tau=1.0, margin=0.3)
    assert t.sum() == pytest.approx(1.0) and t[0] - t[1] >= 0.3 - 1e-12
    assert kd_target(np.array([1.0, 0.0]), np.array([0.0, 3.0]), gold=0, alpha=0.2, tau=1.0)[0] - \
        kd_target(np.array([1.0, 0.0]), np.array([0.0, 3.0]), gold=0, alpha=0.2, tau=1.0)[1] == pytest.approx(MARGIN)
