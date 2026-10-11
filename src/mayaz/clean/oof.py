"""Probe items for out-of-fold label cleaning.

Cleanlab needs one fixed-K probability matrix per source, but training items carry option subsets. A probe
item renders a training row over its full option set, so an out-of-fold student scores every label. Sets larger
than MAX_OPTIONS (banking77, clinc150) keep gold plus the teacher's most likely distractors; the missing labels
get the floor probability when the matrix is assembled. Probe targets follow v1's row rule and are only used
for rendering and validation, never for training.
"""
from __future__ import annotations

import numpy as np

from mayaz.data.items import _floor, row_target
from mayaz.data.schema import MAX_OPTIONS
from mayaz.data.sources import Row
from mayaz.eval.metrics import bucket_of

PROBE_SUFFIX = "#probe"


def probe_item(r: Row, teacher: dict[str, float] | None, max_options: int = MAX_OPTIONS) -> dict:
    keys = [o["key"] for o in r.options]
    gi = keys.index(r.gold)
    if r.gold_dist is not None or teacher is not None:
        target = row_target(r, teacher)[0]  # v1's rule: gold stays the argmax
        dist = np.array([target[k] for k in keys], float)
    else:
        dist = 0.5 / len(keys) + 0.5 * np.eye(len(keys))[gi]
    chosen = list(range(len(keys)))
    if len(keys) > max_options:
        others = [i for i in np.argsort(-dist, kind="stable") if i != gi][: max_options - 1]
        chosen = sorted([gi, *others])
    p = _floor(dist[chosen])
    sub = [r.options[i] for i in chosen]
    return {
        "id": r.row_id + PROBE_SUFFIX, "source": r.source, "group": r.group, "type": r.type,
        "state": r.state, "question": r.question, "options": [dict(o) for o in sub],
        "target": {o["key"]: float(x) for o, x in zip(sub, p, strict=True)}, "gold": r.gold, "hard_negatives": [],
        "meta": {"n_options": len(sub), "bucket": bucket_of(len(sub)), "n_full": len(keys), "row_id": r.row_id,
                 "label_source": "probe", "disputed": False},
    }
