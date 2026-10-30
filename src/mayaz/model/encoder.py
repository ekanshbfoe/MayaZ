"""ModernBERT-compatible encoder with explicit position ids and attention masks.

Parameter names match transformers' ModernBertModel, so Ettin checkpoints load directly. Unlike the reference
implementation, the sliding-window mask is computed from *position ids*, not sequence offsets, and the caller
passes both masks: that is what keeps the parallel option layout order-free past the 128-token window.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

import torch
import torch.nn.functional as F
from torch import nn


@dataclass(frozen=True)
class EncoderConfig:
    vocab_size: int
    hidden_size: int
    intermediate_size: int
    num_layers: int
    num_heads: int
    global_every: int = 3
    local_window: int = 128  # total window; a token sees positions within local_window // 2 either side
    global_theta: float = 160_000.0
    local_theta: float = 160_000.0
    norm_eps: float = 1e-5
    pad_id: int = 50283
    dropout: float = 0.0

    def is_global(self, layer: int) -> bool:
        return layer % self.global_every == 0

    @classmethod
    def from_hf(cls, d: dict) -> EncoderConfig:
        for flag in ("norm_bias", "attention_bias", "mlp_bias"):
            if d.get(flag, False):
                raise ValueError(f"unsupported ModernBERT variant: {flag}=True")
        if d.get("hidden_activation", "gelu") != "gelu":
            raise ValueError(f"unsupported activation {d['hidden_activation']}")
        return cls(vocab_size=d["vocab_size"], hidden_size=d["hidden_size"], intermediate_size=d["intermediate_size"],
                   num_layers=d["num_hidden_layers"], num_heads=d["num_attention_heads"],
                   global_every=d.get("global_attn_every_n_layers", 3), local_window=d.get("local_attention", 128),
                   global_theta=float(d.get("global_rope_theta", 160_000.0)),
                   local_theta=float(d.get("local_rope_theta", 10_000.0)), norm_eps=d.get("norm_eps", 1e-5),
                   pad_id=d.get("pad_token_id", 50283))


def tiny_config(**kw) -> EncoderConfig:
    """Random-init test config: Ettin's vocabulary, window and global/local pattern at a fraction of the width."""
    base = dict(vocab_size=50368, hidden_size=64, intermediate_size=96, num_layers=2, num_heads=4)
    return EncoderConfig(**{**base, **kw})


def attention_masks(segment_ids: torch.Tensor, position_ids: torch.Tensor, half_window: int
                    ) -> tuple[torch.Tensor, torch.Tensor]:
    """Boolean [B, 1, L, L] masks (True = may attend) for global and local layers.

    Shared tokens (segment 0) see every real token; option tokens see shared tokens and their own option; padding
    (segment -1) sees only itself, so no row is fully masked. Local layers additionally require
    |position_i - position_j| <= half_window.
    """
    si, sj = segment_ids[:, :, None], segment_ids[:, None, :]
    real = (si >= 0) & (sj >= 0)
    allowed = real & ((si == 0) | (sj == 0) | (si == sj))
    idx = torch.arange(segment_ids.shape[1], device=segment_ids.device)
    eye = (idx[:, None] == idx[None, :])[None]  # not torch.eye: ONNX Runtime has no bool EyeLike kernel
    allowed = allowed | eye
    near = (position_ids[:, :, None] - position_ids[:, None, :]).abs() <= half_window
    return allowed[:, None], (allowed & (near | eye))[:, None]


class ChunkedMask(NamedTuple):
    """Export-time stand-in for a dense [B, 1, L, L] mask (32M roadmap Phase 0.1): the attention runs by query
    chunks and builds each chunk's mask rows from the ids, so no [L, L] tensor exists in the graph."""
    segment_ids: torch.Tensor
    position_ids: torch.Tensor
    half_window: int | None  # None: global layer (segment rule only)
    q_chunk: int
    l_max: int  # chunk starts are fixed up to here (constant Slices); the last chunk runs to the end of the row


def chunked_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, m: ChunkedMask) -> torch.Tensor:
    """Exactly softmax(QK^T / sqrt(d) masked as attention_masks) V, for q, k, v [B, H, L, d] (inference only)."""
    seg, pos = m.segment_ids, m.position_ids
    sj = seg[:, None, :]
    idx = torch.arange(seg.shape[1], device=seg.device)
    starts = list(range(0, m.l_max, m.q_chunk))
    kt, scale, outs = k.transpose(-1, -2), 1.0 / math.sqrt(q.shape[-1]), []
    for n, s in enumerate(starts):
        e = starts[n + 1] if n + 1 < len(starts) else None
        si = seg[:, s:e, None]
        eye = idx[s:e, None] == idx[None, :]
        allowed = ((si >= 0) & (sj >= 0) & ((si == 0) | (sj == 0) | (si == sj))) | eye
        if m.half_window is not None:
            allowed = allowed & (((pos[:, s:e, None] - pos[:, None, :]).abs() <= m.half_window) | eye)
        scores = torch.matmul(q[:, :, s:e], kt) * scale
        outs.append(torch.matmul(torch.softmax(scores.masked_fill(~allowed[:, None], float("-inf")), -1), v))
    return torch.cat(outs, dim=2)


def rotary(position_ids: torch.Tensor, head_dim: int, theta: float, dtype: torch.dtype
           ) -> tuple[torch.Tensor, torch.Tensor]:
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, device=position_ids.device).float() / head_dim))
    freqs = position_ids[..., None].float() * inv_freq
    emb = torch.cat((freqs, freqs), dim=-1)[:, None]  # [B, 1, L, head_dim]
    return emb.cos().to(dtype), emb.sin().to(dtype)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


class Embeddings(nn.Module):
    def __init__(self, cfg: EncoderConfig):
        super().__init__()
        self.tok_embeddings = nn.Embedding(cfg.vocab_size, cfg.hidden_size, padding_idx=cfg.pad_id)
        self.norm = nn.LayerNorm(cfg.hidden_size, eps=cfg.norm_eps, bias=False)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.drop(self.norm(self.tok_embeddings(input_ids)))


class Attention(nn.Module):
    def __init__(self, cfg: EncoderConfig):
        super().__init__()
        self.num_heads, self.head_dim = cfg.num_heads, cfg.hidden_size // cfg.num_heads
        self.Wqkv = nn.Linear(cfg.hidden_size, 3 * cfg.hidden_size, bias=False)
        self.Wo = nn.Linear(cfg.hidden_size, cfg.hidden_size, bias=False)
        self.dropout = cfg.dropout

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        b, L, _ = x.shape
        q, k, v = self.Wqkv(x).view(b, L, 3, self.num_heads, self.head_dim).unbind(dim=2)
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        q, k = q * cos + _rotate_half(q) * sin, k * cos + _rotate_half(k) * sin
        if isinstance(mask, ChunkedMask):
            out = chunked_attention(q, k, v, mask)
        else:
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask,
                                                 dropout_p=self.dropout if self.training else 0.0)
        return self.Wo(out.transpose(1, 2).reshape(b, L, -1))


class MLP(nn.Module):
    def __init__(self, cfg: EncoderConfig):
        super().__init__()
        self.Wi = nn.Linear(cfg.hidden_size, 2 * cfg.intermediate_size, bias=False)
        self.act = nn.GELU()
        self.drop = nn.Dropout(cfg.dropout)
        self.Wo = nn.Linear(cfg.intermediate_size, cfg.hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        inp, gate = self.Wi(x).chunk(2, dim=-1)
        return self.Wo(self.drop(self.act(inp) * gate))


class Layer(nn.Module):
    def __init__(self, cfg: EncoderConfig, first: bool = False):
        super().__init__()
        self.attn_norm = nn.Identity() if first else nn.LayerNorm(cfg.hidden_size, eps=cfg.norm_eps, bias=False)
        self.attn = Attention(cfg)
        self.mlp_norm = nn.LayerNorm(cfg.hidden_size, eps=cfg.norm_eps, bias=False)
        self.mlp = MLP(cfg)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.attn_norm(x), cos, sin, mask)
        return x + self.mlp(self.mlp_norm(x))


class Encoder(nn.Module):
    def __init__(self, cfg: EncoderConfig):
        super().__init__()
        self.cfg = cfg
        self.embeddings = Embeddings(cfg)
        self.layers = nn.ModuleList(Layer(cfg, first=i == 0) for i in range(cfg.num_layers))
        self.final_norm = nn.LayerNorm(cfg.hidden_size, eps=cfg.norm_eps, bias=False)
        self.apply(self._init)

    @staticmethod
    def _init(m: nn.Module) -> None:
        if isinstance(m, nn.Linear | nn.Embedding):
            with torch.no_grad():  # truncated normal (std 0.02, ±2σ), as ModernBERT; normal+clamp is ~10x faster
                m.weight.normal_(0.0, 0.02).clamp_(-0.04, 0.04)

    def forward(self, input_ids: torch.Tensor, position_ids: torch.Tensor, global_mask: torch.Tensor,
                local_mask: torch.Tensor) -> torch.Tensor:
        x = self.embeddings(input_ids)
        hd = self.cfg.hidden_size // self.cfg.num_heads
        rope_g = rotary(position_ids, hd, self.cfg.global_theta, x.dtype)
        rope_l = rope_g if self.cfg.local_theta == self.cfg.global_theta else rotary(
            position_ids, hd, self.cfg.local_theta, x.dtype)
        for i, layer in enumerate(self.layers):
            g = self.cfg.is_global(i)
            x = layer(x, *(rope_g if g else rope_l), global_mask if g else local_mask)
        return self.final_norm(x)


def load_encoder(path: str | Path) -> Encoder:
    """Build an Encoder from a Hugging Face ModernBERT folder (config.json + pytorch_model.bin|model.safetensors).
    The `model.` prefix of *ForMaskedLM checkpoints is stripped; the MLM head and decoder are ignored."""
    path = Path(path)
    cfg = EncoderConfig.from_hf(json.loads((path / "config.json").read_text()))
    if (path / "model.safetensors").exists():
        from safetensors.torch import load_file
        sd = load_file(path / "model.safetensors")
    else:
        sd = torch.load(path / "pytorch_model.bin", map_location="cpu", weights_only=True)
    sd = {k.removeprefix("model."): v for k, v in sd.items() if not k.startswith(("head.", "decoder."))}
    enc = Encoder(cfg)
    enc.load_state_dict(sd, strict=True)
    return enc
