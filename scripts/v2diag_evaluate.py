"""V2 diagnostic suite, jobs E1-E3 (Kaggle CPU): score diagnose + self-built items with the released V1 tiers.

Usage: python scripts/v2diag_evaluate.py --items K0_OUT --release RELEASE_DIR --tiers mayaz-68m
           [--shard 0 --n-shards 2] [--workers 4] --out OUT
Inference path = the shipped server code: app.inference.Model.decide (renderer, ONNX Runtime CPU session with one
thread, temperatures, tournament above 64 options), one item at a time; no HTTP. `--workers` processes each hold
their own single-threaded session; items go to shards by a hash of the item id, so every item's result is
independent of the sharding. Afterwards 2% of the items (by hash) are re-scored in a fresh pool with a different
worker assignment and must match bit for bit, or the job fails.
Only K0_OUT/diagnose/*.jsonl and K0_OUT/suites/*.jsonl are read; any path into the sealed half raises.
Writes OUT/preds_<tier>_s<shard>.jsonl (private Kaggle output, never downloaded) and OUT/run_<tier>_s<shard>.json.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from multiprocessing import get_context
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "server"))
os.environ.setdefault("OMP_NUM_THREADS", "1")

from mayaz.diag.split import assert_not_sealed  # noqa: E402

LABEL = "Self-run diagnose half, unofficial"
SERVED = {"mayaz-17m": "mayaz_fp32.onnx", "mayaz-32m": "mayaz_fp32.onnx", "mayaz-68m": "mayaz_int8_embed8.onnx"}
_MODEL = None


def log(msg: str) -> None:
    print(f"[{LABEL}] {msg}", flush=True)


def bucket_of(item_id: str, n: int, salt: str = "shard") -> int:
    return int.from_bytes(hashlib.blake2b(f"{salt}|{item_id}".encode(), digest_size=8).digest(), "little") % n


def load_items(root: Path) -> list[dict]:
    items = []
    for sub in ("diagnose", "suites"):
        for p in sorted((root / sub).glob("*.jsonl")):
            assert_not_sealed(p)
            items += [json.loads(x) for x in open(p)]
    return items


def _init(rel: str, tier: str) -> None:
    global _MODEL
    from app.inference import Model
    d = Path(rel) / tier
    _MODEL = Model(d / SERVED[tier], d / "tokenizer.json", d / "temperatures.json")


def _score(it: dict) -> dict:
    from mayaz.model.render import render_item
    from mayaz.text import option_text, state_text
    t = time.perf_counter()
    r = _MODEL.decide(it["type"], it["state"], it["question"], [(o["key"], o["description"]) for o in it["options"]])
    ms = 1000 * (time.perf_counter() - t)
    full = kept = None
    if len(it["options"]) <= 64:
        tok = _MODEL.tok
        rend = render_item({"type": it["type"], "state": it["state"], "question": it["question"],
                            "options": [{"key": o["key"], "text": option_text(it["type"], o["key"], o["description"])}
                                        for o in it["options"]]}, tok)
        full, kept = len(tok.ids(state_text(it["state"]))), rend.state_len
    return {"id": it["id"], "probs": r["probabilities"], "choice": r["choice"], "confidence": r["confidence"],
            "tokens": r["tokens"], "state_tokens": full, "state_kept": kept, "ms": round(ms, 2)}


def run(items: list[dict], rel: str, tier: str, workers: int) -> list[dict]:
    with get_context("spawn").Pool(workers, initializer=_init, initargs=(rel, tier)) as pool:
        return sorted(pool.map(_score, items, chunksize=8), key=lambda r: r["id"])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", required=True)
    ap.add_argument("--release", required=True)
    ap.add_argument("--tiers", nargs="+", required=True)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--n-shards", type=int, default=1)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    items = [it for it in load_items(Path(a.items)) if bucket_of(it["id"], a.n_shards) == a.shard]
    import onnxruntime
    for tier in a.tiers:
        t0 = time.time()
        log(f"{tier}: shard {a.shard}/{a.n_shards}, {len(items)} items, {a.workers} workers")
        res = run(items, a.release, tier, a.workers)
        secs = time.time() - t0
        recheck = [it for it in items if bucket_of(it["id"], 50, "recheck") == 0]
        again = {r["id"]: r for r in run(list(reversed(recheck)), a.release, tier, max(1, a.workers - 1))}
        first = {r["id"]: r for r in res}
        bad = [i for i in again if again[i]["probs"] != first[i]["probs"]]
        if bad:
            raise SystemExit(f"[{LABEL}] determinism check failed for {len(bad)} items, e.g. {bad[:3]}")
        with open(out / f"preds_{tier}_s{a.shard}.jsonl", "w") as f:
            for r in res:
                f.write(json.dumps(r) + "\n")
        info = {"label": LABEL, "tier": tier, "shard": a.shard, "n_shards": a.n_shards, "items": len(res),
                "seconds": round(secs, 1), "workers": a.workers, "recheck_items": len(again), "recheck_identical": True,
                "served_file": SERVED[tier], "onnxruntime": onnxruntime.__version__, "python": sys.version.split()[0],
                "cpu_count": os.cpu_count()}
        (out / f"run_{tier}_s{a.shard}.json").write_text(json.dumps(info, indent=1))
        log(f"{tier}: {len(res)} items in {secs:.0f} s; recheck {len(again)} items identical")


if __name__ == "__main__":
    main()
