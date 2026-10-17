"""Family step 3: knowledge-distillation targets from the 68M teacher.

target = α·t_v1 + (1−α)·softmax(z_teacher / τ), then the gold option is kept on top by margin ≥ MARGIN (the v2
arbitration rule). By the loop's folding identity, CE(student, target) = α·CE(student, t_v1) +
(1−α)·CE(student, teacher_τ): soft cross-entropy only, the student at T = 1 (no T² factor), calibrated afterwards by
the per-bucket temperatures like every other model.
"""
from __future__ import annotations

import numpy as np

from mayaz.data.arbitrate import MARGIN, enforce_margin

__all__ = ["MARGIN", "distil_items", "kd_target"]


def kd_target(t_v1: np.ndarray, z_teacher: np.ndarray, gold: int, alpha: float, tau: float,
              margin: float = MARGIN) -> np.ndarray:
    z = np.asarray(z_teacher, np.float64) / tau
    p = np.exp(z - z.max())
    p /= p.sum()
    t = alpha * np.asarray(t_v1, np.float64) + (1 - alpha) * p
    return enforce_margin(t / t.sum(), gold, margin)


def distil_items(items: list[dict], logits: dict[str, dict], alpha: float, tau: float
                 ) -> tuple[list[dict], dict[str, int]]:
    """Retarget each item that has teacher logits ({id: {"keys", "logits"}}); others are returned unchanged."""
    out, stats = [], {"retargeted": 0, "missing_teacher": 0}
    for it in items:
        z = logits.get(it["id"])
        if z is None:
            out.append(it)
            stats["missing_teacher"] += 1
            continue
        keys = [o["key"] for o in it["options"]]
        if sorted(z["keys"]) != sorted(keys):
            raise ValueError(f"{it['id']}: teacher option keys {z['keys']} != item option keys {keys}")
        zt = dict(zip(z["keys"], z["logits"], strict=True))
        t = kd_target(np.array([it["target"][k] for k in keys]), np.array([zt[k] for k in keys]),
                      keys.index(it["gold"]), alpha, tau)
        out.append({**it, "target": {k: float(v) for k, v in zip(keys, t, strict=True)},
                    "meta": {**it.get("meta", {}), "kd": {"alpha": alpha, "tau": tau}}})
        stats["retargeted"] += 1
    return out, stats
