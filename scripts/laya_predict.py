"""Score MayaZ-format items with Laya (convaiinnovations/laya) for the V2-vs-Laya evaluation (engineer request
2026-10-29; doc/eval/V2_VS_LAYA.md). Runs on a Kaggle GPU kernel only (kaggle/v2laya), one process per GPU.

Usage: python scripts/laya_predict.py --items [NAME=]FILE_OR_DIR [...] --model DIR --out OUT.jsonl
           [--shard 0 --n-shards 4] [--device cuda] [--threads N] [--limit N] [--heartbeat-s 300]
           [--only-bare]
Each item goes to Laya through its own package API, exactly as its users call it (agent.predict(state, questions),
as JevBench's laya_local adapter does):
  noul    {"type": "noul", "instructions": question}                    -> P(true) = answer["noul"]
  choice  {"type": "choice", "instructions": question, "criteria": {key: option description}}
  score   {"type": "score", "instructions": question, "criteria": [level description, ...]} -> levels by index
An option with no description reaches Laya in the same English words MayaZ renders (mayaz.text.humanize_label:
criterion key "card arrival" with no description, which Laya renders as the bare label), not the raw snake_case key
(engineer decision 2026-10-29, Fable VL-5); answers map back to the item's keys. --only-bare scores only the items
that have such an option (the VL-5 re-run).
Probabilities are Laya's own (its shipped temperatures); the report refits temperatures for every model on calib-dev.
An item Laya cannot answer (e.g. options past its head_max_len) is recorded with "error", choice None and uniform
probabilities (for the calibration metrics); the report scores it as wrong and counts it (Fable VL-3).
Items go to shards by the same id hash as v2diag_evaluate.py, so a result never depends on the sharding.
Only diagnose/ and suites-style files are read; a path into a sealed half raises.
Writes rows {"id", "set", "probs", "choice", "confidence", "tokens", "ms"[, "error"]}, the shape of v2diag predictions.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mayaz.diag.split import assert_not_sealed  # noqa: E402
from mayaz.text import humanize_label  # noqa: E402


def bucket_of(item_id: str, n: int, salt: str = "shard") -> int:  # = v2diag_evaluate.bucket_of
    return int.from_bytes(hashlib.blake2b(f"{salt}|{item_id}".encode(), digest_size=8).digest(), "little") % n


def option_desc(o: dict) -> str:
    return (o.get("description") or o.get("text") or "").strip()


def has_bare_option(item: dict) -> bool:
    """An option with no description (Laya would otherwise see only its raw key)."""
    return item["type"] in ("choice", "score") and any(not option_desc(o) for o in item["options"])


def laya_keys(item: dict) -> list[str]:
    """Laya's criterion key per option: the item key when the option has a description, else its English label.
    A label that would collide with another option's key or label falls back to the raw key."""
    keys = [o["key"] for o in item["options"]]
    out, seen = [], set(keys)
    for o in item["options"]:
        lab = humanize_label(o["key"]) if not option_desc(o) else o["key"]
        if lab != o["key"] and lab in seen:
            lab = o["key"]
        seen.add(lab)
        out.append(lab)
    return out if len(set(out)) == len(out) else keys


def to_question(item: dict) -> dict:
    """The Laya question for one MayaZ item (option order kept)."""
    t = item["type"]
    q = {"type": t, "instructions": item["question"]}
    if t == "choice":
        q["criteria"] = {lk: (option_desc(o) or None) for lk, o in zip(laya_keys(item), item["options"], strict=True)}
    elif t == "score":
        q["criteria"] = [option_desc(o) or humanize_label(o["key"]) for o in item["options"]]
    elif t != "noul":
        raise ValueError(f"{item['id']}: unknown type {t!r}")
    return q


def to_probs(item: dict, answer: dict) -> dict[str, float]:
    """Laya's answer as probabilities over the item's option keys."""
    keys = [o["key"] for o in item["options"]]
    t = item["type"]
    if not isinstance(answer, dict) or answer.get("type") != t:
        raise ValueError("missing or mistyped answer")
    if t == "noul":
        if set(keys) != {"true", "false"}:
            raise ValueError(f"noul keys {keys}")
        p = float(answer["noul"])
        probs = {"true": p, "false": 1.0 - p}
    elif t == "choice":
        probs = {k: float(answer["probabilities"][lk]) for k, lk in zip(keys, laya_keys(item), strict=True)}
    else:
        probs = {k: float(answer["probabilities"][str(i)]) for i, k in enumerate(keys)}
    s = sum(probs.values())
    if not s > 0:
        raise ValueError("probabilities sum to 0")
    return {k: v / s for k, v in probs.items()}


def score_item(agent, item: dict) -> dict:
    t0 = time.perf_counter()
    row = {"id": item["id"], "set": item.get("_set")}
    try:
        out = agent.predict(item["state"], {"decision": to_question(item)})
        probs = to_probs(item, (out or {}).get("answers", {}).get("decision"))
        row["tokens"] = int(((out or {}).get("usage") or {}).get("input_tokens") or 0)
    except Exception as e:  # noqa: BLE001 - an unanswerable item is counted and scored wrong
        keys = [o["key"] for o in item["options"]]
        probs = {k: 1.0 / len(keys) for k in keys}
        row["error"] = f"{type(e).__name__}: {str(e)[:200]}"
        row["tokens"] = 0
    choice = max(probs, key=probs.get) if "error" not in row else None
    row.update({"probs": probs, "choice": choice, "confidence": max(probs.values()),
                "ms": round(1000 * (time.perf_counter() - t0), 2)})
    return row


def load_items(specs: list[str]) -> list[dict]:
    """specs: NAME=FILE_OR_DIR (or a bare path, NAME = its stem). Each item gets "_set" = NAME for a file, NAME/<stem>
    for each file of a directory, so equal ids in different sets (e.g. PAWS validation vs test rows) stay apart."""
    items = []
    for spec in specs:
        name, _, path = spec.rpartition("=")
        p = Path(path)
        name = name or p.stem
        for f in sorted(p.glob("*.jsonl")) if p.is_dir() else [p]:
            assert_not_sealed(f)
            tag = f"{name}/{f.stem}" if p.is_dir() else name
            with open(f) as fh:
                items += [{**json.loads(x), "_set": tag} for x in fh if x.strip()]
    return items


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", nargs="+", required=True)
    ap.add_argument("--model", required=True, help="local snapshot of convaiinnovations/laya")
    ap.add_argument("--out", required=True)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--n-shards", type=int, default=1)
    ap.add_argument("--device", default=None)
    ap.add_argument("--threads", type=int, default=0, help="torch CPU threads (0 = torch default)")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--heartbeat-s", type=float, default=300)
    ap.add_argument("--only-bare", action="store_true", help="only items with an option that has no description")
    a = ap.parse_args()
    import laya
    import torch

    if a.threads:
        torch.set_num_threads(a.threads)
    items = [it for it in load_items(a.items) if bucket_of(it["id"], a.n_shards) == a.shard
             and (not a.only_bare or has_bare_option(it))]
    if a.limit:
        items = items[:a.limit]
    agent = laya.load(a.model, device=a.device)
    tag = f"[laya shard {a.shard}/{a.n_shards}]"
    print(tag, "laya", getattr(laya, "__version__", "?"), "device", agent.device, "items", len(items), flush=True)
    t0 = beat = time.time()
    errors = 0
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w") as f:
        for i, it in enumerate(items, 1):
            r = score_item(agent, it)
            errors += "error" in r
            f.write(json.dumps(r) + "\n")
            if time.time() - beat >= a.heartbeat_s or i == len(items):
                beat = time.time()
                f.flush()
                rate = i / max(beat - t0, 1e-9)
                print(f"{tag} {i}/{len(items)} items, {rate:.1f}/s, errors {errors}, "
                      f"eta {(len(items) - i) / rate / 60:.1f} min", flush=True)
    print(tag, "done", json.dumps({"items": len(items), "errors": errors, "s": round(time.time() - t0)}), flush=True)


if __name__ == "__main__":
    main()
