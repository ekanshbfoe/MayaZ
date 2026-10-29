"""Score MayaZ-format items with a released MayaZ tier for the V2-vs-Laya evaluation (engineer request 2026-10-29).
Runs on a Kaggle CPU kernel only (kaggle/v2laya), one single-threaded process per core.

Usage: python scripts/mayaz_predict_items.py --items [NAME=]FILE_OR_DIR [...] --release DIR/mayaz-17m --out OUT.jsonl
           [--shard 0 --n-shards 4] [--limit N] [--heartbeat-s 300]
Inference path = the shipped server code (app.inference.Model, ONNX Runtime CPU, one thread, the release's
temperatures and render.json):
  - suite / diagnose items (options carry "description") go through Model.decide, as v2diag_evaluate.py does
    (renderer, temperatures, tournament above 64 options);
  - training-format items (options carry the rendered "text": calib-dev, calib-holdout, proxy and yes/no dev) are
    scored on that text with Model._probs at the release's render config (all of them have <= 64 options).
Items go to shards by the v2diag id hash. A path into a sealed half raises. Rows have the v2diag prediction shape.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "server"))
sys.path.insert(0, str(ROOT / "src"))
os.environ.setdefault("OMP_NUM_THREADS", "1")

from mayaz.diag.split import assert_not_sealed  # noqa: E402

DIRECT_MAX = 64


def bucket_of(item_id: str, n: int, salt: str = "shard") -> int:
    import hashlib
    return int.from_bytes(hashlib.blake2b(f"{salt}|{item_id}".encode(), digest_size=8).digest(), "little") % n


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


def score_item(model, it: dict) -> dict:
    t0 = time.perf_counter()
    keys = [o["key"] for o in it["options"]]
    if all("description" in o or "text" not in o for o in it["options"]):
        r = model.decide(it["type"], it["state"], it["question"],
                         [(o["key"], o.get("description")) for o in it["options"]])
        probs, tokens = r["probabilities"], r["tokens"]
    else:
        if len(keys) > DIRECT_MAX:
            raise ValueError(f"{it['id']}: {len(keys)} text options exceed {DIRECT_MAX}")
        p, tokens = model._probs({"type": it["type"], "state": it["state"], "question": it["question"],
                                  "options": [{"key": o["key"], "text": o["text"]} for o in it["options"]]},
                                 model.render_for(len(keys)))
        probs = dict(zip(keys, (float(x) for x in p), strict=True))
    choice = max(probs, key=probs.get)
    return {"id": it["id"], "set": it.get("_set"), "probs": probs, "choice": choice, "confidence": probs[choice],
            "tokens": int(tokens), "ms": round(1000 * (time.perf_counter() - t0), 2)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", nargs="+", required=True)
    ap.add_argument("--release", required=True, help="tier folder: mayaz_fp32.onnx, tokenizer.json, temperatures.json")
    ap.add_argument("--out", required=True)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--n-shards", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--heartbeat-s", type=float, default=300)
    a = ap.parse_args()
    from app.inference import Model

    rel = Path(a.release)
    model = Model(rel / "mayaz_fp32.onnx", rel / "tokenizer.json", rel / "temperatures.json")
    items = [it for it in load_items(a.items) if bucket_of(it["id"], a.n_shards) == a.shard]
    if a.limit:
        items = items[:a.limit]
    tag = f"[mayaz {rel.parent.name} shard {a.shard}/{a.n_shards}]"
    print(tag, "items", len(items), flush=True)
    t0 = beat = time.time()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w") as f:
        for i, it in enumerate(items, 1):
            f.write(json.dumps(score_item(model, it)) + "\n")
            if time.time() - beat >= a.heartbeat_s or i == len(items):
                beat = time.time()
                f.flush()
                rate = i / max(beat - t0, 1e-9)
                print(f"{tag} {i}/{len(items)} items, {rate:.1f}/s, eta {(len(items) - i) / rate / 60:.1f} min",
                      flush=True)
    print(tag, "done", json.dumps({"items": len(items), "s": round(time.time() - t0)}), flush=True)


if __name__ == "__main__":
    main()
