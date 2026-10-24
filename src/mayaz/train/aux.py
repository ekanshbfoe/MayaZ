"""V2 auxiliary training terms (all off by default; the V1 loss is the plain weighted soft-CE).

- Logit adjustment (Menon et al. 2021, in-loss form): during training only, add tau * log(prior_t(y)) to each
  option's logit, with prior_t the template's training label prior. Inference uses the raw logits, so the model is
  pushed to explain the label beyond what the template alone predicts. Zero inference cost.
- Band penalty (hedging control): for yes/no items whose target is clearly decided (|q_yes - 0.5| > 0.3), penalise
  p_yes inside the band: ReLU(0.3 - |p_yes - 0.5|)^2.
- Group terms over items that share `cgroup` in one micro-batch and have the same option keys: equal gold ->
  symmetric KL between their distributions (paraphrase / noise / reordering consistency); different gold ->
  hinge margin on each item's log p(own gold) - log p(other's gold) (minimal pairs, negation edits, swaps).
- Pair contrast (g19): for two items of one cgroup with different gold, a ranking hinge across the pair - item i's
  log-odds of its gold over the partner's gold must exceed item j's by `margin`. A shift both items share cancels,
  so the gradient follows only what differs between the two inputs (for PAWS: the word order). The hinge above is a
  per-item margin for two-option items (Fable post-g18 G18-3); this term is the cross-item one.
"""
from __future__ import annotations

import math
from collections import defaultdict

import numpy as np
import torch

BAND = 0.3


def template_priors(items: list[dict], max_keys: int = 5, smooth: float = 1.0, min_n: int = 20) -> dict[str, dict]:
    """template -> {key: prior} from the gold labels of training items whose template has a fixed small key set."""
    keysets, counts = {}, defaultdict(lambda: defaultdict(float))
    for it in items:
        t = it.get("meta", {}).get("template")
        if t is None:
            continue
        ks = tuple(sorted(o["key"] for o in it["options"]))
        if len(ks) > max_keys or keysets.setdefault(t, ks) != ks:
            keysets[t] = None  # mixed key sets: no prior for this template
            continue
        counts[t][it["gold"]] += 1
    out = {}
    for t, ks in keysets.items():
        n = sum(counts[t].values())
        if ks is None or n < min_n:
            continue
        out[t] = {k: (counts[t][k] + smooth) / (n + smooth * len(ks)) for k in ks}
    return out


def prior_adjustment(item: dict, priors: dict[str, dict], keys: list[str]) -> np.ndarray:
    p = priors.get(item.get("meta", {}).get("template"))
    if not p:
        return np.zeros(len(keys))
    return np.array([math.log(p.get(k, 1e-6)) for k in keys])


def band_penalty(logits: torch.Tensor, target: torch.Tensor, yes_idx: torch.Tensor,
                 gate: str = "target") -> torch.Tensor:
    """Per-item penalty [B]; zero for items without a yes option (yes_idx < 0). gate="target": only items whose soft
    target is decided (|q_yes - .5| > BAND); gate="gold": every yes/no item, because its gold label is decided even
    when a teacher's soft target sits inside the band (R9: the target gate silently switches the penalty off there)."""
    has = yes_idx >= 0
    idx = yes_idx.clamp(min=0)[:, None]
    p_yes = torch.softmax(logits.float(), -1).gather(1, idx)[:, 0]
    q_yes = target.gather(1, idx)[:, 0]
    decided = has if gate == "gold" else has & ((q_yes - 0.5).abs() > BAND)
    return torch.where(decided, torch.relu(BAND - (p_yes - 0.5).abs()) ** 2, torch.zeros_like(p_yes))


def group_terms(logits: torch.Tensor, opt_mask: torch.Tensor, gold: torch.Tensor, keys: list[tuple],
                cgroups: list[str | None], margin: float = 1.0) -> tuple[torch.Tensor, torch.Tensor, int]:
    """(sum of symmetric KL over agreeing pairs, sum of hinge margins over disagreeing pairs, number of pairs)."""
    logp = torch.log_softmax(logits.float().masked_fill(~opt_mask, -1e4), -1)
    by = defaultdict(list)
    for i, g in enumerate(cgroups):
        if g is not None:
            by[g].append(i)
    kl = logits.new_zeros((), dtype=torch.float32)
    hinge = logits.new_zeros((), dtype=torch.float32)
    n = 0
    for idx in by.values():
        for a in range(len(idx)):
            for b in range(a + 1, len(idx)):
                i, j = idx[a], idx[b]
                if keys[i] != keys[j]:
                    continue
                k = len(keys[i])
                li, lj = logp[i, :k], logp[j, :k]
                n += 1
                if gold[i] == gold[j]:
                    kl = kl + 0.5 * ((li.exp() * (li - lj)).sum() + (lj.exp() * (lj - li)).sum())
                else:
                    gi, gj = int(gold[i]), int(gold[j])
                    hinge = hinge + torch.relu(margin - (li[gi] - li[gj])) + torch.relu(margin - (lj[gj] - lj[gi]))
    return kl, hinge, n


def pair_contrast(logits: torch.Tensor, opt_mask: torch.Tensor, gold: torch.Tensor, keys: list[tuple],
                  cgroups: list[str | None], margin: float = 2.0, prefix: str = "") -> tuple[torch.Tensor, int]:
    """(sum over disagreeing pairs of one cgroup starting with `prefix` of relu(margin - [d_i - d_j]), pairs), with
    d_x = log p_x(gold_i) - log p_x(gold_j): item i must prefer its own gold over j's more than item j does."""
    logp = torch.log_softmax(logits.float().masked_fill(~opt_mask, -1e4), -1)
    by = defaultdict(list)
    for i, g in enumerate(cgroups):
        if g is not None and g.startswith(prefix):
            by[g].append(i)
    loss = logits.new_zeros((), dtype=torch.float32)
    n = 0
    for idx in by.values():
        for a in range(len(idx)):
            for b in range(a + 1, len(idx)):
                i, j = idx[a], idx[b]
                if keys[i] != keys[j] or gold[i] == gold[j]:
                    continue
                gi, gj = int(gold[i]), int(gold[j])
                d = (logp[i, gi] - logp[i, gj]) - (logp[j, gi] - logp[j, gj])
                loss = loss + torch.relu(margin - d)
                n += 1
    return loss, n
