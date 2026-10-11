"""Weight averaging (model soups) for MayaZ checkpoints of identical architecture."""
from __future__ import annotations

import torch


def average_states(states: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
    """Uniform average of floating-point tensors; non-float buffers are taken from the first state."""
    keys = states[0].keys()
    if any(s.keys() != keys for s in states):
        raise ValueError("checkpoints have different parameter names")
    out = {}
    for k in keys:
        v = states[0][k]
        out[k] = torch.stack([s[k].float() for s in states]).mean(0).to(v.dtype) if v.is_floating_point() else v
    return out
