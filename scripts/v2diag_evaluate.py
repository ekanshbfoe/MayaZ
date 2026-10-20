"""V2 diagnostic suite, jobs E1-E3 (Kaggle CPU): score diagnose + self-built items with the released V1 tiers.

Usage: python scripts/v2diag_evaluate.py --items K0_OUT --release RELEASE_DIR --tiers mayaz-68m
           [--shard 0 --n-shards 2] [--workers 4] [--limit N] --out OUT
RELEASE_DIR holds one folder per tier (RELEASE_DIR/mayaz-68m/tokenizer.json, ...). Before any pool starts, every tier
is loaded in the main process and one forward pass is run (preflight); any failure exits with status 1. A worker
whose model fails to load records the error and every item it receives raises it, so pool.map fails fast instead of
the pool re-spawning crashed initializers forever. --limit N scores only the first N items (smoke test).
Checkpointing: predictions stream to OUT/preds_<tier>_<sfx>.jsonl as they arrive (flushed every 50). At --deadline
(unix time; the Kaggle runner sets start + 11 h, under Kaggle's 12 h limit) scoring stops, the recheck runs on what
was scored, run_<tier>_<sfx>.json records complete=false and the remaining count, and the job exits 0 so Kaggle
keeps the output. A continuation (--part N, --done <earlier output dirs>) scores only the missing items; sfx is
s<shard> for part 0 and s<shard>_p<N> after, so K5 merges every part (and fails on duplicates or gaps).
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
_INIT_ERROR = None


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


def tier_files(rel: str, tier: str) -> tuple[Path, Path, Path]:
    d = Path(rel) / tier
    files = (d / SERVED[tier], d / "tokenizer.json", d / "temperatures.json")
    missing = [str(f) for f in files if not f.is_file()]
    if missing:
        raise FileNotFoundError(f"{tier}: missing {missing}")
    return files


def load_model(rel: str, tier: str):
    from app.inference import Model
    return Model(*tier_files(rel, tier))


def preflight(rel: str, tiers: list[str], item: dict) -> None:
    """Load every tier and run one forward pass in the main process; exit 1 on any failure."""
    global _MODEL
    for tier in tiers:
        try:
            _MODEL = load_model(rel, tier)
            r = _score(item)
            assert abs(sum(r["probs"].values()) - 1) < 1e-3, r["probs"]
        except Exception as e:  # noqa: BLE001 - any failure here must stop the job
            log(f"preflight FAILED for {tier}: {type(e).__name__}: {e}")
            sys.exit(1)
        log(f"preflight ok: {tier} ({SERVED[tier]}), {r['tokens']} tokens, {r['ms']} ms")
    _MODEL = None


def _init(rel: str, tier: str) -> None:
    global _MODEL, _INIT_ERROR
    try:
        _MODEL = load_model(rel, tier)
    except Exception as e:  # noqa: BLE001 - re-raised per item so pool.map fails instead of re-spawning
        _INIT_ERROR = f"{type(e).__name__}: {e}"


def _score(it: dict) -> dict:
    from mayaz.model.render import render_item
    from mayaz.text import option_text, state_text
    if _MODEL is None:
        raise RuntimeError(f"model failed to load in worker: {_INIT_ERROR}")
    t = time.perf_counter()
    r = _MODEL.decide(it["type"], it["state"], it["question"], [(o["key"], o["description"]) for o in it["options"]])
    ms = 1000 * (time.perf_counter() - t)
    full = kept = None
    if len(it["options"]) <= 64:
        tok = _MODEL.tok
        rend = render_item({"type": it["type"], "state": it["state"], "question": it["question"],
                            "options": [{"key": o["key"], "text": option_text(it["type"], o["key"], o["description"])}
                                        for o in it["options"]]}, tok,
                           _MODEL.render_for(len(it["options"])))  # Fable C9: the release's render.json
        full, kept = len(tok.ids(state_text(it["state"]))), rend.state_len
    return {"id": it["id"], "probs": r["probabilities"], "choice": r["choice"], "confidence": r["confidence"],
            "tokens": r["tokens"], "state_tokens": full, "state_kept": kept, "ms": round(ms, 2)}


def consume(results, total: int, sink, deadline: float, tier: str, clock=time.time) -> tuple[list[dict], bool]:
    """Write each result to `sink` as it arrives; stop once `clock()` passes `deadline` (0 = none).
    Returns (results, finished)."""
    out, t0 = [], clock()
    for r in results:
        out.append(r)
        sink.write(json.dumps(r) + "\n")
        if len(out) % 50 == 0:
            sink.flush()
        if len(out) % 1000 == 0:
            rate = len(out) / max(clock() - t0, 1e-9)
            log(f"{tier}: {len(out)}/{total} items, {rate:.2f} items/s, eta {(total - len(out)) / rate / 60:.0f} min")
        if deadline and clock() >= deadline and len(out) < total:
            sink.flush()
            log(f"{tier}: time budget reached after {len(out)}/{total} items; stopping (results kept)")
            return out, False
    sink.flush()
    return out, True


def run(items: list[dict], rel: str, tier: str, workers: int, sink=None, deadline: float = 0.0):
    """Score items in a fresh pool. With a sink, results stream to it and the pool stops at the deadline."""
    with get_context("spawn").Pool(workers, initializer=_init, initargs=(rel, tier)) as pool:
        it = pool.imap_unordered(_score, items, chunksize=8)
        if sink is None:
            return sorted(it, key=lambda r: r["id"]), True
        res, finished = consume(it, len(items), sink, deadline, tier)
        if not finished:
            pool.terminate()
    return sorted(res, key=lambda r: r["id"]), finished


def suffix(shard: int, part: int) -> str:
    return f"s{shard}" if part == 0 else f"s{shard}_p{part}"


def done_ids(dirs: list[str], tier: str, shard: int) -> set[str]:
    """Item ids already scored for this tier and shard by earlier parts (their preds_<tier>_s<shard>*.jsonl)."""
    ids: set[str] = set()
    for d in dirs:
        for p in sorted(Path(d).rglob(f"preds_{tier}_s{shard}*.jsonl")):
            assert_not_sealed(p)
            for line in open(p):
                if line.strip():
                    ids.add(json.loads(line)["id"])
    return ids


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", required=True)
    ap.add_argument("--release", required=True)
    ap.add_argument("--tiers", nargs="+", required=True)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--n-shards", type=int, default=1)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--deadline", type=float, default=0.0, help="unix time after which scoring stops (0 = none)")
    ap.add_argument("--part", type=int, default=0, help="continuation number; names the output files")
    ap.add_argument("--done", nargs="*", default=[], help="output dirs of earlier parts; their items are skipped")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    items = [it for it in load_items(Path(a.items)) if bucket_of(it["id"], a.n_shards) == a.shard]
    if a.limit:
        items = items[:a.limit]
    preflight(a.release, a.tiers, items[0])
    import onnxruntime
    sfx = suffix(a.shard, a.part)
    for tier in a.tiers:
        done = done_ids(a.done, tier, a.shard)
        todo = [it for it in items if it["id"] not in done]
        info = {"label": LABEL, "tier": tier, "shard": a.shard, "n_shards": a.n_shards, "part": a.part,
                "shard_items": len(items), "done_before": len(items) - len(todo), "limit": a.limit,
                "workers": a.workers, "served_file": SERVED[tier], "onnxruntime": onnxruntime.__version__,
                "python": sys.version.split()[0], "cpu_count": os.cpu_count()}
        if not todo:
            log(f"{tier}: all {len(items)} items already scored by earlier parts")
            continue
        if a.deadline and time.time() >= a.deadline:
            log(f"{tier}: time budget already used; {len(todo)} items left for the next part")
            info |= {"items": 0, "complete": False, "remaining": len(todo)}
            (out / f"run_{tier}_{sfx}.json").write_text(json.dumps(info, indent=1))
            continue
        t0 = time.time()
        log(f"{tier}: shard {a.shard}/{a.n_shards} part {a.part}, {len(todo)} items "
            f"({len(items) - len(todo)} done before), {a.workers} workers")
        with open(out / f"preds_{tier}_{sfx}.jsonl", "w") as f:
            res, finished = run(todo, a.release, tier, a.workers, sink=f, deadline=a.deadline)
        secs = time.time() - t0
        scored = {r["id"] for r in res}
        recheck = [it for it in todo if it["id"] in scored and bucket_of(it["id"], 50, "recheck") == 0] \
            or [it for it in todo if it["id"] in scored][:1]
        again = {r["id"]: r for r in run(list(reversed(recheck)), a.release, tier, max(1, a.workers - 1))[0]}
        first = {r["id"]: r for r in res}
        bad = [i for i in again if again[i]["probs"] != first[i]["probs"]]
        if bad:
            raise SystemExit(f"[{LABEL}] determinism check failed for {len(bad)} items, e.g. {bad[:3]}")
        info |= {"items": len(res), "seconds": round(secs, 1), "complete": finished, "remaining": len(todo) - len(res),
                 "recheck_items": len(again), "recheck_identical": True}
        (out / f"run_{tier}_{sfx}.json").write_text(json.dumps(info, indent=1))
        log(f"{tier}: {len(res)}/{len(todo)} items in {secs:.0f} s; recheck {len(again)} items identical"
            + ("" if finished else f"; INCOMPLETE, {len(todo) - len(res)} items left for part {a.part + 1}"))


if __name__ == "__main__":
    main()
