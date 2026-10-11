"""Validation metrics and failing-case extraction."""
from __future__ import annotations

from collections import defaultdict

import numpy as np
import torch

from mayaz.eval.metrics import BUCKETS, Decision, accuracy, bucket_of, ece, kl_from_gold
from mayaz.train.data import Example, micro_batches, to_batch

MODEL_KEYS = ("input_ids", "position_ids", "segment_ids", "q_mask", "opt_start", "opt_end", "opt_mask")


@torch.no_grad()
def predict(model, examples: list[Example], device: str = "cpu", token_budget: int = 32768, fp16: bool = False
            ) -> list[np.ndarray]:
    was_training = model.training
    model.eval()
    lengths = [len(e.rendered.input_ids) for e in examples]
    out: list[np.ndarray | None] = [None] * len(examples)
    for mb in micro_batches(list(range(len(examples))), lengths, token_budget):
        b = to_batch([examples[i] for i in mb])
        with torch.autocast("cuda", dtype=torch.float16, enabled=fp16 and device.startswith("cuda")):
            logits = model(**{k: b[k].to(device) for k in MODEL_KEYS})
        p = torch.softmax(logits.float(), -1).cpu().numpy().astype(np.float64)
        for row, i in enumerate(mb):
            out[i] = p[row, : len(examples[i].keys)]
    model.train(was_training)
    return out


def _block(exs: list[Example], probs: list[np.ndarray]) -> dict:
    ds = [Decision(e.item["type"], e.keys, p, e.target, e.keys[e.gold]) for e, p in zip(exs, probs, strict=True)]
    soft_ce = float(np.mean([-(e.target * np.log(np.clip(p, 1e-12, None))).sum()
                             for e, p in zip(exs, probs, strict=True)]))
    brier = float(np.mean([((p - e.target) ** 2).sum() for e, p in zip(exs, probs, strict=True)]))
    return {"n": len(ds), "accuracy": accuracy(ds), "soft_ce": soft_ce, "brier": brier, "kl": kl_from_gold(ds),
            "ece": ece(ds)}


def evaluate(examples: list[Example], probs: list[np.ndarray]) -> dict:
    """accuracy = argmax vs gold label (ties split); soft_ce = -Σ t log p; brier = Σ (p - t)^2 vs the soft target."""
    groups: dict[str, dict[str, list[int]]] = {"by_bucket": defaultdict(list), "by_type": defaultdict(list),
                                               "by_source": defaultdict(list)}
    for i, e in enumerate(examples):
        groups["by_bucket"][bucket_of(len(e.keys))].append(i)
        groups["by_type"][e.item["type"]].append(i)
        groups["by_source"][e.item["source"]].append(i)
    out = {"overall": _block(examples, probs)}
    for name, g in groups.items():
        keys = [b for b in BUCKETS if b in g] if name == "by_bucket" else sorted(g)
        out[name] = {k: _block([examples[i] for i in g[k]], [probs[i] for i in g[k]]) for k in keys}
    return out


def failing_cases(examples: list[Example], probs: list[np.ndarray], under: float = 0.5) -> list[dict]:
    """Items the student fails: wrong argmax, or p_student(gold) < under * p_teacher(gold) (approved rule)."""
    rows = []
    for e, p in zip(examples, probs, strict=True):
        reasons = []
        if int(np.argmax(p)) != e.gold:
            reasons.append("wrong_argmax")
        if p[e.gold] < under * e.target[e.gold]:
            reasons.append("under_confident")
        if reasons:
            it = e.item
            rows.append({"id": it["id"], "source": it["source"], "type": it["type"],
                         "bucket": bucket_of(len(e.keys)), "label_source": it["meta"].get("label_source"),
                         "disputed": it["meta"].get("disputed"), "gold": e.keys[e.gold],
                         "predicted": e.keys[int(np.argmax(p))], "p_gold": float(p[e.gold]),
                         "t_gold": float(e.target[e.gold]), "reasons": reasons,
                         "target": dict(zip(e.keys, e.target.round(6).tolist(), strict=True)),
                         "pred": dict(zip(e.keys, p.round(6).tolist(), strict=True)),
                         "state": it["state"], "question": it["question"], "options": it["options"]})
    return rows
