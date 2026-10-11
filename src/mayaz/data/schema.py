"""MayaZ decision item schema and validator. validate_item returns a list of errors (empty = valid)."""
from __future__ import annotations

from mayaz.eval.metrics import bucket_of
from mayaz.text import RESERVED

TYPES = ("choice", "score", "noul")
REQUIRED = ("id", "source", "group", "type", "state", "question", "options", "target", "gold",
            "hard_negatives", "meta")
MIN_OPTIONS, MAX_OPTIONS = 2, 64
SUM_TOL = 1e-3


def _has_reserved(s: str) -> bool:
    return any(t in s for t in RESERVED)


def validate_item(x: dict) -> list[str]:
    errs = [f"missing {k}" for k in REQUIRED if k not in x]
    if errs:
        return errs
    if x["type"] not in TYPES:
        errs.append(f"unknown type {x['type']!r}")
    for f in ("state", "question"):
        if not isinstance(x[f], str) or not x[f].strip():
            errs.append(f"empty {f}")
        elif _has_reserved(x[f]):
            errs.append(f"reserved token in {f}")
    opts = x["options"]
    keys = [o.get("key") for o in opts]
    if not MIN_OPTIONS <= len(opts) <= MAX_OPTIONS:
        errs.append(f"n_options {len(opts)} outside [{MIN_OPTIONS}, {MAX_OPTIONS}]")
    if len(set(keys)) != len(keys):
        errs.append("duplicate option keys")
    for o in opts:
        t = o.get("text")
        if not isinstance(t, str) or not t.strip():
            errs.append(f"empty option text for {o.get('key')!r}")
        elif _has_reserved(t):
            errs.append(f"reserved token in option {o.get('key')!r}")
    tgt = x["target"]
    if set(tgt) != set(keys):
        errs.append("target keys != option keys")
    else:
        if abs(sum(tgt.values()) - 1) >= SUM_TOL:
            errs.append(f"target sums to {sum(tgt.values()):.4f}")
        if any(not (p > 0) for p in tgt.values()):
            errs.append("target has non-positive probability")
        if x["gold"] not in tgt or tgt[x["gold"]] < max(tgt.values()):
            errs.append("gold is not argmax(target)")
    hn = x["hard_negatives"]
    if not set(hn) <= set(keys):
        errs.append("hard negative not an option")
    if x["gold"] in hn:
        errs.append("gold in hard negatives")
    meta = x["meta"]
    if meta.get("n_options") != len(opts):
        errs.append("meta.n_options mismatch")
    if MIN_OPTIONS <= len(opts) and meta.get("bucket") != bucket_of(len(opts)):
        errs.append("meta.bucket mismatch")
    return errs
