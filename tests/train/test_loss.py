"""M3.1: soft cross-entropy only — no policy-gradient / REINFORCE term."""
import math
import re
from pathlib import Path

import torch

from mayaz.train.loss import soft_cross_entropy

NEG = -1e4


def test_hand_computed_three_options():
    logits = torch.tensor([[1.0, 2.0, 0.5]])
    t = torch.tensor([[0.2, 0.7, 0.1]])
    lse = math.log(math.exp(1.0) + math.exp(2.0) + math.exp(0.5))
    want = -(0.2 * (1.0 - lse) + 0.7 * (2.0 - lse) + 0.1 * (0.5 - lse))
    got = soft_cross_entropy(logits, t, torch.ones(1, 3, dtype=torch.bool))
    assert abs(got.item() - want) < 1e-6


def test_student_equal_teacher_gives_entropy_and_zero_grad():
    t = torch.tensor([[0.5, 0.3, 0.2]])
    logits = t.log().clone().requires_grad_(True)
    loss = soft_cross_entropy(logits, t, torch.ones(1, 3, dtype=torch.bool)).sum()
    loss.backward()
    entropy = -(t * t.log()).sum()
    assert abs(loss.item() - entropy.item()) < 1e-6
    assert logits.grad.abs().max() < 1e-6


def test_minimum_at_target():
    t = torch.tensor([[0.6, 0.3, 0.1]])
    m = torch.ones(1, 3, dtype=torch.bool)
    at = soft_cross_entropy(t.log(), t, m).item()
    for d in (torch.tensor([[0.2, -0.1, -0.1]]), torch.tensor([[-0.3, 0.0, 0.3]])):
        assert soft_cross_entropy(t.log() + d, t, m).item() > at


def test_padded_slots_contribute_nothing():
    logits = torch.tensor([[1.0, 2.0, NEG, NEG]])
    t = torch.tensor([[0.4, 0.6, 0.0, 0.0]])
    m = torch.tensor([[True, True, False, False]])
    a = soft_cross_entropy(logits, t, m)
    b = soft_cross_entropy(logits[:, :2], t[:, :2], m[:, :2])
    torch.testing.assert_close(a, b)
    # even garbage targets in padded slots are ignored
    t2 = t.clone()
    t2[0, 2:] = 0.5
    torch.testing.assert_close(soft_cross_entropy(logits, t2, m), a)


def test_no_rl_terms_anywhere_in_training_code():
    src = Path(__file__).resolve().parents[2] / "src" / "mayaz" / "train"
    text = "\n".join(p.read_text() for p in src.glob("*.py")).lower()
    for pat in (r"reinforce", r"policy.?gradient", r"advantage", r"reward", r"baseline_value"):
        assert not re.search(pat, text), pat
