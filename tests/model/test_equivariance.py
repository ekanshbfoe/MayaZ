"""M2.5: permutation equivariance, including rows far past the 128-token local attention window."""
import numpy as np
import pytest
import torch

import mayaz.model.decision as decision
from mayaz.model.encoder import attention_masks
from tests.model.conftest import batch_of, make_item, option_texts

ATOL = 1e-5
LONG_STATE = "The ledger lists a pending card payment, a reversed transfer and two fee lines. " * 25  # ~450 tokens


def probs(model, tok, item):
    with torch.no_grad():
        return torch.softmax(model(**batch_of(tok, [item])), -1)[0]


def permuted(item, perm):
    return {**item, "options": [item["options"][i] for i in perm]}


@pytest.mark.parametrize("k", [2, 5, 20, 40])
@pytest.mark.parametrize("state", ["short", "long"])
def test_permutation_equivariance(tiny_model, tok, k, state):
    item = make_item(option_texts(k), state=LONG_STATE if state == "long" else "Card charged twice.")
    base = probs(tiny_model, tok, item)
    rng = np.random.default_rng(k)
    for _ in range(3):
        perm = rng.permutation(k).tolist()
        torch.testing.assert_close(probs(tiny_model, tok, permuted(item, perm)), base[perm], atol=ATOL, rtol=0)


def test_long_row_really_exceeds_window(tok):
    b = batch_of(tok, [make_item(option_texts(20), state=LONG_STATE)])
    assert b["input_ids"].shape[1] > 4 * 128  # sequence offsets span many windows ...
    assert b["position_ids"].max() > 128  # ... and so do the positions


def _swap_shuffle_check(model, tok, item, k):
    """Max |Δp| under reversal. A control passes when this exceeds the equivariance test's own tolerance, i.e. the
    real test would have caught the order effect."""
    base = probs(model, tok, item)
    perm = list(reversed(range(k)))
    return (probs(model, tok, permuted(item, perm)) - base[perm]).abs().max().item()


def test_control_sequential_positions_break_equivariance(tiny_model, tok, monkeypatch):
    """Negative control: with ordinary increasing position ids the same test must fail."""
    real = batch_of

    def sequential(tok_, items, **cfg):
        b = real(tok_, items, **cfg)
        b["position_ids"] = torch.arange(b["input_ids"].shape[1]).expand_as(b["input_ids"]).clone()
        return b

    monkeypatch.setattr(f"{__name__}.batch_of", sequential)
    assert _swap_shuffle_check(tiny_model, tok, make_item(option_texts(5)), 5) > 3 * ATOL


def test_control_offset_window_breaks_equivariance(tiny_model, tok, monkeypatch):
    """Negative control: a sliding window measured in sequence offsets (the reference ModernBERT behaviour)
    breaks equivariance on long rows even with parallel position ids."""

    def offset_window(segment_ids, position_ids, half_window):
        offsets = torch.arange(segment_ids.shape[1]).expand_as(segment_ids)
        g, _ = attention_masks(segment_ids, position_ids, half_window)
        _, loc = attention_masks(segment_ids, offsets, half_window)
        return g, loc & g

    monkeypatch.setattr(decision, "attention_masks", offset_window)
    assert _swap_shuffle_check(tiny_model, tok, make_item(option_texts(20), state=LONG_STATE), 20) > 3 * ATOL
