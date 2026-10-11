"""Training objective: soft cross-entropy against the (floored) teacher distribution. Nothing else."""
from __future__ import annotations

import torch


def soft_cross_entropy(logits: torch.Tensor, target: torch.Tensor, opt_mask: torch.Tensor) -> torch.Tensor:
    """Per-item loss -sum_k t_k log softmax(s)_k over valid options. logits/target/opt_mask: [B, K] -> [B].
    Computed in fp32 so fp16 autocast never feeds log-probabilities of -1e4 padding through half precision."""
    logp = torch.log_softmax(logits.float().masked_fill(~opt_mask, -1e4), dim=-1)
    return -torch.where(opt_mask, target.float() * logp, torch.zeros_like(logp)).sum(-1)
