"""Teacher I/O for Kev's System One server. Standard library only: this file is copied into the Kaggle job."""
from __future__ import annotations

import random
from collections import defaultdict


def build_request(row: dict) -> dict:
    opts = row["options"]
    if row["type"] == "score":
        criteria = [o["text"] for o in opts]
    else:
        criteria = {o["key"]: o["text"] for o in opts}
    return {"model": "kev-latest", "state": row["state"],
            "questions": {"q": {"type": row["type"], "instructions": row["question"], "criteria": criteria}}}


def parse_response(row: dict, resp: dict) -> dict[str, float]:
    ans = resp["answers"]["q"]
    keys = [o["key"] for o in row["options"]]
    if "probabilities" in ans:
        raw = {str(k): float(v) for k, v in ans["probabilities"].items()}
    elif row["type"] == "noul" and "noul" in ans:
        raw = {"true": float(ans["noul"]), "false": 1.0 - float(ans["noul"])}
    else:
        raise ValueError(f"{row['row_id']}: no probabilities in answer")
    if set(raw) != set(keys):
        raise ValueError(f"{row['row_id']}: answer keys {sorted(raw)[:5]} != option keys")
    total = sum(raw.values())
    if not total > 0:
        raise ValueError(f"{row['row_id']}: all-zero distribution")
    return {k: raw[k] / total for k in keys}


def pilot_sample(rows: list[dict], n: int, seed: int = 0) -> list[dict]:
    """Stratified by source: an equal share per source (or all of a small source), deterministic."""
    by = defaultdict(list)
    for r in rows:
        by[r["source"]].append(r)
    rng = random.Random(seed)
    per = max(1, n // len(by))
    out = []
    for s in sorted(by):
        xs = sorted(by[s], key=lambda r: r["row_id"])
        out += rng.sample(xs, min(per, len(xs)))
    rest = sorted({r["row_id"] for r in rows} - {r["row_id"] for r in out})
    extra = set(rng.sample(rest, min(n - len(out), len(rest)))) if len(out) < n else set()
    out += [r for r in rows if r["row_id"] in extra]
    return sorted(out, key=lambda r: r["row_id"])[:n]
