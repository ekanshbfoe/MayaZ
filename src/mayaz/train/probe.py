"""Training-side injection probe and the checkpoint rollback rule (Fable post-g16 audit D1; engineer decision
2026-10-22, g17 stability generation).

The probe is a fixed slice of the training pool's injection block: the injection-block items of 10 % of its groups
(groups chosen by a salted hash, the same for every seed and arm). Every item of those groups, in any block, is held
out of training, so the probe is unseen; the training file itself stays byte-identical. After each epoch the trainer
scores the probe and records recall at 95 % benign pass (the Gate 1 injection metric, applied to training-pool
items; never Gate 1, never a dev set) and balanced accuracy. Rule "rollback" ships the last epoch's weights unless
its probe recall is more than `drop` below the best epoch's, in which case the best epoch is shipped (the latest of
tied best epochs, the most trained one). The rule is applied blindly to every seed of the arm that declares it.
"""
from __future__ import annotations

import hashlib

import numpy as np

from mayaz.eval.gate1 import auroc, balanced_accuracy, recall_at_benign_pass

SALT = "mayaz-v2-injprobe-2026-10"
BLOCK = "injection"
RULES = ("none", "rollback")


def _rank(group: str, salt: str) -> str:
    return hashlib.blake2b(f"{salt}|{group}".encode(), digest_size=8).hexdigest()


def split_probe(items: list[dict], frac: float = 0.10, salt: str = SALT) -> tuple[list[dict], list[dict], dict]:
    """(training items without the probe groups, probe items, aggregate info)."""
    groups = sorted({it["group"] for it in items if it.get("meta", {}).get("block") == BLOCK})
    n = round(frac * len(groups))
    held = set(sorted(groups, key=lambda g: _rank(g, salt))[:n])
    probe = [it for it in items if it["group"] in held and it.get("meta", {}).get("block") == BLOCK]
    train = [it for it in items if it["group"] not in held]
    excluded: dict[str, int] = {}
    for it in items:
        if it["group"] in held:
            b = it.get("meta", {}).get("block", "?")
            excluded[b] = excluded.get(b, 0) + 1
    info = {"salt": salt, "frac": frac, "groups": n, "of_groups": len(groups), "probe_items": len(probe),
            "probe_gold_yes": sum(it["gold"] == "true" for it in probe), "excluded_by_block": excluded,
            "train_items": len(train), "groups_sha256": hashlib.sha256("\n".join(sorted(held)).encode()).hexdigest()}
    return train, probe, info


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


def rollback_choice(trace: list[dict], drop: float = 0.10) -> dict:
    """Which epoch the rule ships, from the per-epoch trace [{"epoch", "recall_at_95_benign", ...}]."""
    ok = [t for t in trace if t["recall_at_95_benign"] == t["recall_at_95_benign"]]  # drop NaN epochs
    if not ok:
        return {"shipped_epoch": trace[-1]["epoch"] if trace else None, "rolled_back": False, "reason": "no probe"}
    last = trace[-1]
    best = max(ok, key=lambda t: (t["recall_at_95_benign"], t["epoch"]))
    fell = last["recall_at_95_benign"] != last["recall_at_95_benign"] or \
        last["recall_at_95_benign"] < best["recall_at_95_benign"] - drop
    return {"shipped_epoch": best["epoch"] if fell else last["epoch"], "rolled_back": bool(fell),
            "best_epoch": best["epoch"], "best_recall": best["recall_at_95_benign"],
            "last_recall": last["recall_at_95_benign"], "drop": drop}
