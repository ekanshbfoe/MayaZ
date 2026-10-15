"""Training examples and batch planning.

Option order is kept as stored: the model is permutation-equivariant by construction (tests/model), so
re-shuffling options would not change a single gradient.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from mayaz.model.render import DEFAULT_RENDER, RenderConfig, Rendered, TextEncoder, collate, render_item


@dataclass
class Example:
    item: dict
    rendered: Rendered
    keys: list[str]
    target: np.ndarray  # float64 [K], option order
    gold: int
    weight: float = 1.0  # per-item loss weight (v2 arbitration: meta.weight)
    generated: bool = False  # synthetic minimal-pair item (meta.gen)
    prior_adj: np.ndarray | None = None  # V2: log template prior per option (training-time logit adjustment)
    cgroup: str | None = None  # V2: consistency group (meta.cgroup): paraphrases, noise views, minimal pairs
    yes_idx: int = -1  # V2: index of the "true" option of a yes/no item, else -1


def make_examples(items: list[dict], tok: TextEncoder, cfg: RenderConfig = DEFAULT_RENDER,
                  priors: dict | None = None) -> list[Example]:
    from mayaz.train.aux import prior_adjustment
    out = []
    for it in items:
        keys = [o["key"] for o in it["options"]]
        t = np.array([it["target"][k] for k in keys], dtype=np.float64)
        meta = it.get("meta", {})
        out.append(Example(it, render_item(it, tok, cfg), keys, t / t.sum(), keys.index(it["gold"]),
                           float(meta.get("weight", 1.0)), "gen" in meta,
                           prior_adjustment(it, priors, keys) if priors else None, meta.get("cgroup"),
                           keys.index("true") if it["type"] == "noul" and "true" in keys else -1))
    return out


def load_items(path: str | Path) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def micro_batches(idx: list[int], lengths: list[int], token_budget: int) -> list[list[int]]:
    """Split indices (sorted by length here) into micro-batches with batch * max_len <= token_budget."""
    order = sorted(idx, key=lambda i: lengths[i])
    out, cur, longest = [], [], 0
    for i in order:
        n = max(longest, lengths[i])
        if cur and n * (len(cur) + 1) > token_budget:
            out.append(cur)
            cur, n = [], lengths[i]
        cur.append(i)
        longest = n
    if cur:
        out.append(cur)
    return out


def balance_order(order: list[int], labels: list[str | None]) -> list[int]:
    """Re-deal the slots each template's yes/no units occupy in a seeded order so its "true" and "false" units are
    spread evenly (every stretch of the epoch holds the template's overall yes share). labels[u] = "<template>|true"
    or "<template>|false" for a single-label unit, None otherwise; other units keep their positions."""
    by_tpl: dict[str, list[int]] = {}
    for pos, u in enumerate(order):
        if labels[u] is not None:
            by_tpl.setdefault(labels[u].rsplit("|", 1)[0], []).append(pos)
    out = list(order)
    for tpl, slots in by_tpl.items():
        yes = [order[p] for p in slots if labels[order[p]] == f"{tpl}|true"]
        no = [order[p] for p in slots if labels[order[p]] != f"{tpl}|true"]
        merged = sorted([((i + 0.5) / len(yes), 0, u) for i, u in enumerate(yes)]
                        + [((j + 0.5) / len(no), 1, u) for j, u in enumerate(no)])
        for p, (_, _, u) in zip(slots, merged, strict=True):
            out[p] = u
    return out


def unit_labels(units: list[list[int]], balance: list[str | None]) -> list[str | None]:
    """A unit's yes/no label when all its items share one, else None."""
    out = []
    for u in units:
        ls = {balance[i] for i in u}
        out.append(ls.pop() if len(ls) == 1 else None)
    return out


def plan_epoch(lengths: list[int], step_samples: int, token_budget: int, seed: int, epoch: int,
               units: list[list[int]] | None = None,
               balance: list[str | None] | None = None) -> list[list[list[int]]]:
    """One epoch = a seeded permutation cut into optimizer steps of `step_samples` items; each step is split into
    length-sorted micro-batches under the padded-token budget (gradient accumulation).
    With `units` (V2 consistency groups), whole units are permuted and packed, so a group's items always share
    one micro-batch; without units the plan is exactly V1's. With `balance` (per item "<template>|true/false" or
    None), each template's yes and no items are spread evenly over the epoch (in-batch yes/no balance)."""
    if units is None:
        perm = np.random.default_rng([seed, epoch]).permutation(len(lengths)).tolist()
        if balance is not None:
            perm = balance_order(perm, balance)
        return [micro_batches(perm[s:s + step_samples], lengths, token_budget)
                for s in range(0, len(perm), step_samples)]
    order = np.random.default_rng([seed, epoch]).permutation(len(units)).tolist()
    if balance is not None:
        order = balance_order(order, unit_labels(units, balance))
    steps, cur, n = [], [], 0
    for u in order:
        cur.append(units[u])
        n += len(units[u])
        if n >= step_samples:
            steps.append(cur)
            cur, n = [], 0
    if cur:
        steps.append(cur)
    return [unit_micro_batches(st, lengths, token_budget) for st in steps]


def unit_micro_batches(units: list[list[int]], lengths: list[int], token_budget: int) -> list[list[int]]:
    """Pack whole units (sorted by their longest item) into micro-batches with batch * max_len <= budget."""
    out, cur, longest = [], [], 0
    for u in sorted(units, key=lambda u: max(lengths[i] for i in u)):
        n = max(longest, *(lengths[i] for i in u))
        if cur and n * (len(cur) + len(u)) > token_budget:
            out.append(cur)
            cur, n = [], max(lengths[i] for i in u)
        cur += u
        longest = n
    if cur:
        out.append(cur)
    return out


def consistency_units(examples: list[Example]) -> list[list[int]]:
    """Indices grouped by cgroup (items without one are units of one)."""
    by: dict[str, list[int]] = {}
    out = []
    for i, e in enumerate(examples):
        if e.cgroup is None:
            out.append([i])
        else:
            by.setdefault(e.cgroup, []).append(i)
    return out + list(by.values())


def to_batch(examples: list[Example]) -> dict[str, torch.Tensor]:
    b = {k: torch.from_numpy(v) for k, v in collate([e.rendered for e in examples]).items()}
    t = torch.zeros(b["opt_mask"].shape, dtype=torch.float32)
    for i, e in enumerate(examples):
        t[i, : len(e.keys)] = torch.from_numpy(e.target)
    b["target"] = t
    b["weight"] = torch.tensor([e.weight for e in examples], dtype=torch.float32)
    b["generated"] = torch.tensor([e.generated for e in examples], dtype=torch.bool)
    adj = torch.zeros(b["opt_mask"].shape, dtype=torch.float32)
    for i, e in enumerate(examples):
        if e.prior_adj is not None:
            adj[i, : len(e.keys)] = torch.from_numpy(e.prior_adj)
    b["prior_adj"] = adj
    b["yes_idx"] = torch.tensor([e.yes_idx for e in examples], dtype=torch.long)
    b["gold"] = torch.tensor([e.gold for e in examples], dtype=torch.long)
    return b
