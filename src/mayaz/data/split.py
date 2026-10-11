"""Deterministic group splits decided by a hash of the group id.

- assign_split: train 90 / calib 5 / test 5.
- split_calib: calib halves. calib_dev is for checkpoint selection, teacher temperature fits and soups;
  calib_holdout is for reporting only and is never sent to a relabeller or generator.
- assign_fold: k-fold cross-validation folds over train (out-of-fold student predictions for Cleanlab).
"""
from __future__ import annotations

import hashlib

FRACTIONS = (("train", 0.90), ("calib", 0.05), ("test", 0.05))


def _unit(key: str) -> float:
    h = hashlib.blake2b(key.encode(), digest_size=8).digest()
    return int.from_bytes(h, "little") / 2**64


def assign_split(group: str, seed: int = 0) -> str:
    u = _unit(f"{seed}|{group}")
    acc = 0.0
    for name, frac in FRACTIONS:
        acc += frac
        if u < acc:
            return name
    return FRACTIONS[-1][0]


def split_calib(group: str, seed: int = 0) -> str:
    return "calib_dev" if _unit(f"calib-half|{seed}|{group}") < 0.5 else "calib_holdout"


def assign_fold(group: str, k: int = 5, seed: int = 0) -> int:
    """Out-of-fold cross-validation fold; all items of a group share one fold."""
    return min(int(_unit(f"oof-fold|{seed}|{group}") * k), k - 1)
