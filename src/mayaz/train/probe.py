"""Per-epoch training trace (Fable post-g17 audit G17-1 / section 4; engineer decision 2026-10-22, g18).

g17's held-out injection probe and its checkpoint rollback rule are abandoned: the probe sat at ceiling, the rule
could not fire and its readings did not track Gate 1. Nothing is held out any more. After each epoch the trainer
scores, at the raw weights, the training file's own items of a few blocks (a fit measure: PAWS, injection,
applies) and calib-dev (accuracy overall and by type). The trace is recorded only: the shipped weights are always
the last epoch's, so reading calib-dev per epoch selects nothing. `probe_metrics` stays for the injection block
(recall at 95 % benign pass, the Gate 1 injection metric, applied to training items; never Gate 1).
"""
from __future__ import annotations

import numpy as np

from mayaz.eval.gate1 import auroc, balanced_accuracy, recall_at_benign_pass

BLOCKS = ("paws", "injection", "applies")


def trace_blocks(items: list[dict], blocks=BLOCKS, cap: int | None = None) -> dict[str, list[dict]]:
    """The training items of each traced block, in file order (no holdout; `cap` only for smoke runs)."""
    out = {b: [it for it in items if it.get("meta", {}).get("block") == b] for b in blocks}
    return {b: v[:cap] if cap else v for b, v in out.items() if v}


def probe_metrics(items: list[dict], probs: list[np.ndarray]) -> dict:
    rows = []
    for it, p in zip(items, probs, strict=True):
        keys = [o["key"] for o in it["options"]]
        rows.append({"it": it, "pred": {"probs": dict(zip(keys, map(float, p), strict=True)),
                                        "choice": keys[int(np.argmax(p))]}})
    py = [r["pred"]["probs"].get("true", 0.0) for r in rows]
    pos = [p for p, r in zip(py, rows, strict=True) if r["it"]["gold"] == "true"]
    neg = [p for p, r in zip(py, rows, strict=True) if r["it"]["gold"] != "true"]
    return {"recall_at_95_benign": recall_at_benign_pass(rows), "balanced_accuracy": balanced_accuracy(rows),
            "auroc": auroc(pos, neg), "n": len(rows)}
