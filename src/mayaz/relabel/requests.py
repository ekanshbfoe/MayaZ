"""Request lines for the open-weight relabel job (V2.4), built from the full-option probe rows."""
from __future__ import annotations

import random
from collections import defaultdict

from mayaz.relabel.prompts import candidates


def build_request(probe: dict, student: dict[str, float] | None, kev: dict[str, float] | None) -> dict:
    return {"row_id": probe["meta"]["row_id"], "source": probe["source"], "type": probe["type"],
            "state": probe["state"], "question": probe["question"], "options": probe["options"],
            "gold": probe["gold"], "cand": candidates(probe, student, kev)}


def stratified_sample(probes: list[dict], n: int, seed: int = 0, exclude: set[str] | None = None) -> list[dict]:
    """An equal share per source (deterministic), skipping row ids in `exclude`."""
    by: dict[str, list[dict]] = defaultdict(list)
    for p in probes:
        if not exclude or p["meta"]["row_id"] not in exclude:
            by[p["source"]].append(p)
    rng = random.Random(seed)
    per = max(1, n // len(by))
    out = []
    for s in sorted(by):
        xs = sorted(by[s], key=lambda p: p["meta"]["row_id"])
        out += rng.sample(xs, min(per, len(xs)))
    return out[:n]
