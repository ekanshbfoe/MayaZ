"""Turn canonical Rows plus a target distribution into training items.

- Bucket matrix: each row emits up to `n_items` items in distinct cardinality buckets {2, 3-5, 6-20, 21+}.
- Subsets: the gold option is always kept; about half the distractors are the teacher's most likely wrong
  options (hard negatives), the rest are uniform. Targets are the row distribution restricted to the subset and
  renormalised (Luce choice axiom), then floored at FLOOR and renormalised again.
- Row target: typed-decisions gold is already soft. Otherwise the teacher distribution is used when its argmax
  equals the human gold; if not, the item is "disputed" and the target is 0.5 * teacher + 0.5 * one-hot(gold),
  which keeps the teacher's confusions while guaranteeing gold is the argmax.
- Score items and typed-decisions items keep their full option set (subsets would break ordinal levels and the
  headline benchmark's schemas). noul items are always 2 options.
"""
from __future__ import annotations

import hashlib

import numpy as np

from mayaz.data.schema import MAX_OPTIONS
from mayaz.data.sources import Row
from mayaz.eval.metrics import BUCKETS, bucket_of

FLOOR = 1e-3
BUCKET_RANGE = {"2": (2, 2), "3-5": (3, 5), "6-20": (6, 20), "21+": (21, MAX_OPTIONS)}
FULL_SET_SOURCES = {"typed_decisions"}


def _rng(*parts) -> np.random.Generator:
    h = hashlib.blake2b("|".join(map(str, parts)).encode(), digest_size=8).digest()
    return np.random.default_rng(int.from_bytes(h, "little"))


def allowed_buckets(qtype: str, n: int, source: str) -> list[str]:
    if qtype != "choice" or source in FULL_SET_SOURCES:
        return [bucket_of(n)]
    return [b for b in BUCKETS if BUCKET_RANGE[b][0] <= n]


def assign_buckets(row_id: str, allowed: list[str], n_items: int, seed: int) -> list[str]:
    rng = _rng("bucket", seed, row_id)
    k = min(n_items, len(allowed))
    return [allowed[i] for i in rng.choice(len(allowed), size=k, replace=False)]


def row_target(r: Row, teacher: dict[str, float] | None) -> tuple[dict[str, float], str, bool]:
    keys = [o["key"] for o in r.options]
    if r.gold_dist is not None:
        return {k: float(r.gold_dist[k]) for k in keys}, "gold_soft", False
    if teacher is None:
        raise ValueError(f"{r.row_id}: no soft gold and no teacher distribution")
    t = np.array([teacher[k] for k in keys], float)
    t = t / t.sum()
    gi = keys.index(r.gold)
    if int(np.argmax(t)) == gi:
        return dict(zip(keys, t.tolist(), strict=True)), "teacher", False
    mix = 0.5 * t + 0.5 * np.eye(len(keys))[gi]
    return dict(zip(keys, mix.tolist(), strict=True)), "teacher_gold_mix", True


def _floor(p: np.ndarray) -> np.ndarray:
    p = np.maximum(p / p.sum(), FLOOR)
    return p / p.sum()


def derive_items(r: Row, dist: dict[str, float], label_source: str, disputed: bool,
                 n_items: int, seed: int) -> list[dict]:
    keys = [o["key"] for o in r.options]
    text = {o["key"]: o["text"] for o in r.options}
    full = np.array([dist[k] for k in keys], float)
    gi = keys.index(r.gold)
    others = [i for i in np.argsort(-full, kind="stable") if i != gi]  # distractors, most likely first
    items = []
    for bucket in assign_buckets(r.row_id, allowed_buckets(r.type, len(keys), r.source), n_items, seed):
        rng = _rng("items", seed, r.row_id, bucket)
        lo, hi = BUCKET_RANGE[bucket]
        if r.type != "choice" or r.source in FULL_SET_SOURCES:
            chosen, hard = list(range(len(keys))), []
        else:
            k = int(rng.integers(lo, min(hi, len(keys)) + 1))
            n_hard = k // 2 if k > 2 else int(rng.random() < 0.5)
            hard = others[:n_hard]
            pool = others[n_hard:]
            rest = list(rng.choice(pool, size=k - 1 - n_hard, replace=False)) if k - 1 - n_hard > 0 else []
            chosen = [gi, *hard, *[int(i) for i in rest]]
        order = rng.permutation(len(chosen))
        chosen = [chosen[i] for i in order]
        p = _floor(full[chosen])
        sub_keys = [keys[i] for i in chosen]
        items.append({
            "id": f"{r.row_id}#{bucket}",
            "source": r.source,
            "group": r.group,
            "type": r.type,
            "state": r.state,
            "question": r.question,
            "options": [{"key": k, "text": text[k]} for k in sub_keys],
            "target": dict(zip(sub_keys, p.tolist(), strict=True)),
            "gold": r.gold,
            "hard_negatives": [keys[i] for i in hard],
            "meta": {"n_options": len(sub_keys), "bucket": bucket_of(len(sub_keys)), "label_source": label_source,
                     "disputed": disputed, "row_id": r.row_id},
        })
    return items
