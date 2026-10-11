"""Deterministic group split: train 90 / calib 5 / test 5, decided by a hash of the group id."""
from __future__ import annotations

import hashlib

FRACTIONS = (("train", 0.90), ("calib", 0.05), ("test", 0.05))


def assign_split(group: str, seed: int = 0) -> str:
    h = hashlib.blake2b(f"{seed}|{group}".encode(), digest_size=8).digest()
    u = int.from_bytes(h, "little") / 2**64
    acc = 0.0
    for name, frac in FRACTIONS:
        acc += frac
        if u < acc:
            return name
    return FRACTIONS[-1][0]
