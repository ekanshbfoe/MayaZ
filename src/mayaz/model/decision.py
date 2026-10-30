"""MayaZ decision model: encoder + 1-layer masked head + boundary pointer / bilinear readout.

    h      = head_norm(head_layer(encoder(row)))            one extra full-attention layer, same structural mask
    v_k    = LN(W_v [h(OPT_k) ; h(/OPT_k)])                 final LayerNorm on the option vectors (no bias)
    q      = LN(W_q [h(CLS) ; mean h(question)])
    s_k    = q^T W v_k / sqrt(d)                            padded options are filled with -1e4

Every term that would be constant across options (a scorer bias, a bias on v) is left out: softmax is shift
invariant, so such parameters could never learn.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import nn

from mayaz.model.encoder import ChunkedMask, Encoder, EncoderConfig, Layer, attention_masks, rotary

NEG = -1e4


@dataclass(frozen=True)
class HeadConfig:
    dropout: float = 0.1  # on the gathered vectors, training only


def gather(h: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    """h [B, L, d], idx [B, K] -> [B, K, d]."""
    return torch.gather(h, 1, idx[..., None].expand(-1, -1, h.shape[-1]))


class MayaZ(nn.Module):
    def __init__(self, enc_cfg: EncoderConfig, head_cfg: HeadConfig | None = None, encoder: Encoder | None = None):
        super().__init__()
        head_cfg = head_cfg or HeadConfig()
        self.enc_cfg, self.head_cfg = enc_cfg, head_cfg
        self.encoder = encoder if encoder is not None else Encoder(enc_cfg)
        d = enc_cfg.hidden_size
        self.head_layer = Layer(enc_cfg)
        self.head_norm = nn.LayerNorm(d, eps=enc_cfg.norm_eps)
        self.drop = nn.Dropout(head_cfg.dropout)
        self.proj_v = nn.Linear(2 * d, d)
        self.norm_v = nn.LayerNorm(d, eps=enc_cfg.norm_eps, bias=False)
        self.proj_q = nn.Linear(2 * d, d)
        self.norm_q = nn.LayerNorm(d, eps=enc_cfg.norm_eps)
        self.bilinear = nn.Parameter(torch.randn(d, d) / math.sqrt(d))
        self.attn_chunk: tuple[int, int] | None = None  # (q_chunk, l_max): chunked attention, set for export only
        for m in (self.head_layer, self.proj_v, self.proj_q):
            m.apply(Encoder._init)
        nn.init.zeros_(self.proj_v.bias)
        nn.init.zeros_(self.proj_q.bias)

    def readout(self, input_ids, position_ids, segment_ids, q_mask, opt_start, opt_end, opt_mask) -> dict:
        half = self.enc_cfg.local_window // 2
        if self.attn_chunk is not None:
            if self.training:
                raise RuntimeError("chunked attention is an inference / export path")
            qc, l_max = self.attn_chunk
            g_mask = ChunkedMask(segment_ids, position_ids, None, qc, l_max)
            l_mask = ChunkedMask(segment_ids, position_ids, half, qc, l_max)
        else:
            g_mask, l_mask = attention_masks(segment_ids, position_ids, half)
        h = self.encoder(input_ids, position_ids, g_mask, l_mask)
        hd = self.enc_cfg.hidden_size // self.enc_cfg.num_heads
        h = self.head_norm(self.head_layer(h, *rotary(position_ids, hd, self.enc_cfg.global_theta, h.dtype), g_mask))
        start, end = gather(h, opt_start), gather(h, opt_end)
        v = self.norm_v(self.proj_v(self.drop(torch.cat([start, end], -1))))
        qm = q_mask[..., None].to(h.dtype)
        q_mean = (h * qm).sum(1) / qm.sum(1).clamp(min=1.0)
        q = self.norm_q(self.proj_q(self.drop(torch.cat([h[:, 0], q_mean], -1))))
        logits = torch.einsum("bd,de,bke->bk", q, self.bilinear.to(q.dtype), v) / math.sqrt(q.shape[-1])
        logits = logits.masked_fill(~opt_mask, NEG)
        return {"hidden": h, "start": start, "end": end, "q": q, "v": v, "logits": logits}

    def forward(self, input_ids, position_ids, segment_ids, q_mask, opt_start, opt_end, opt_mask) -> torch.Tensor:
        """Raw logits [B, K]; padded options hold -1e4 (probability exactly 0 after softmax)."""
        return self.readout(input_ids, position_ids, segment_ids, q_mask, opt_start, opt_end, opt_mask)["logits"]
