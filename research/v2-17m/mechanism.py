"""Outer-loop mechanism 1 (bilevel autoresearch, research/v2-17m/outer_log.md): fractional-factorial screening of
the training mixture instead of one-knob-at-a-time recipe edits.

Bottleneck it addresses: g1-g3 changed optimisation and loss knobs (lr, epochs, aux terms, head-and-tail, KD) one
or two at a time; the same two criteria (wide-K regression, calib-dev) failed in every candidate, and the mixture
composition (blocks by option count, NOTA rate, binary share) was never varied. A 2^(3-1) design (I = ABC) over
three mixture factors, crossed with one recipe factor, gives every main effect from 8 runs in one generation.

Interface (mayaz-bilevel-autoresearch): propose(history, k, rng) -> k proposals. numpy only, deterministic.
"""
from __future__ import annotations

import itertools

import numpy as np

# factor: (name, low level, high level) - levels are builder flags / recipe overrides
DATA_FACTORS = (
    ("wide", {"wide": 0}, {"wide": 3000}),                                  # A: wide lists K 24-64
    ("nota", {"nota_rate": 0.15}, {"nota_rate": 0.0}),                      # B: NOTA distractors off
    ("binary", {"paws": 4000, "applies": 2000}, {"paws": 2500, "applies": 1000}),  # C: fewer binary items
)
RECIPE_FACTOR = ("epochs", {"epochs": 5}, {"epochs": 6})                    # D: crossed with every data run


def half_fraction() -> list[tuple[int, int, int]]:
    """2^(3-1) with C = AB in +-1 coding: (-,-,+), (+,-,-), (-,+,-), (+,+,+)."""
    return [(a, b, a * b) for a, b in itertools.product((-1, 1), repeat=2)]


def propose(history: list[dict], k: int, rng: np.random.Generator) -> list[dict]:
    runs = []
    for a, b, c in half_fraction():
        data = {}
        for (_name, lo, hi), lvl in zip(DATA_FACTORS, (a, b, c), strict=True):
            data.update(hi if lvl > 0 else lo)
        for d in (-1, 1):
            runs.append({"arm": {"A_wide": a, "B_nota": b, "C_binary": c, "D_epochs": d},
                         "data": data, "train": RECIPE_FACTOR[2] if d > 0 else RECIPE_FACTOR[1],
                         "hypothesis": "mixture screening: main effects on calib-dev, wide_k error, JevBench",
                         "patch_hint": "build_v2_17m.py flags + epochs; recipe otherwise g3-kd-grp"})
    order = rng.permutation(len(runs))  # randomised run order: GPU / position effects do not alias with factors
    return [runs[i] for i in order][:k]


# g5 (after the F10 dedupe fix): full 2^3 over the block budget that competes with the restored V1 base
G5_FACTORS = (
    ("condaqa", {"condaqa": True}, {"condaqa": False}),                     # A: CondaQA block off
    ("noise", {"noise": 2000}, {"noise": 0}),                               # B: noise views off
    ("epochs", {"epochs": 5}, {"epochs": 6}),                               # C: 6 epochs
)


# g6 (against M1 = g5-h3-e6, data h3, 6 epochs): small CondaQA block x encoder lr x more noise views; each arm
# declares the slice its high levels address (the ratchet needs every declared target to improve beyond its floor)
G6_FACTORS = (
    ("condaqa_n", {"condaqa_n": 0}, {"condaqa_n": 2000}, "condaqa"),      # A
    ("lr_encoder", {"lr_encoder": 1e-4}, {"lr_encoder": 2e-4}, "wide_k"),  # B
    ("noise", {"noise": 2000}, {"noise": 4000}, "noise"),                  # C
)


def full_factorial(k: int) -> list[tuple[int, ...]]:
    """2^k in +-1 coding: every main effect is free of two-factor aliasing."""
    return list(itertools.product((-1, 1), repeat=k))


def main_effects(results: list[dict], metric: str) -> dict[str, float]:
    """results: [{"arm": {...}, metric: value}] -> mean(high) - mean(low) per factor."""
    out = {}
    for f in results[0]["arm"]:
        hi = [r[metric] for r in results if r["arm"][f] > 0]
        lo = [r[metric] for r in results if r["arm"][f] < 0]
        out[f] = float(np.mean(hi) - np.mean(lo)) if hi and lo else float("nan")
    return out
