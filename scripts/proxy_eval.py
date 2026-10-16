"""Score released models on the proxy dev set (Phase 0.4): per-item correctness through the served ONNX path.

Usage: python scripts/proxy_eval.py --proxy data/proxy_dev --release DIR[,DIR...] --out runs/proxy_scores
           [--threads 1] [--max-temp 68]
Each release DIR holds mayaz_fp32.onnx, tokenizer.json and (V2) render.json, like the server's tier folder. The item
is rendered exactly as the server renders it (render.json when present, else the V1 default), argmax of the logits
is the prediction (temperatures do not change argmax). K is at most 8 in the proxy, so no tournament is involved.
Writes OUT/<name>.json: {"name", "n", "score", "score_by_half", "score_by_family", "accuracy", "by_family", "by_half",
"correct": {item_id: 0/1}}. "score" (mayaz.proxy.proxy_score: yes/no families by balanced accuracy, Fable Q2) is the
selection number; plain accuracy is kept for reference. Models already
scored are skipped; before every item the run pauses while the CPU is at or above --max-temp degrees C.
"""
from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from mayaz.model.render import RenderConfig, TextEncoder, collate, render_item
from mayaz.proxy import proxy_score
from mayaz.runtime import Session


def _items(proxy: Path) -> list[dict]:
    return [json.loads(x) for h in ("A", "B") for x in open(proxy / f"proxy_dev_{h}.jsonl") if x.strip()]


def _cpu_temp() -> float:
    temps = [int(p.read_text()) / 1000 for p in Path("/sys/class/thermal").glob("thermal_zone*/temp")]
    return max(temps) if temps else 0.0


def _cool(max_temp: float) -> None:
    """Pause while the CPU is at or above max_temp, until it is 3 degrees below (local box limit: 70 degrees C)."""
    if _cpu_temp() >= max_temp:
        while _cpu_temp() >= max_temp - 3:
            time.sleep(15)


def score(release: Path, items: list[dict], threads: int, max_temp: float = 68.0) -> dict:
    tok = TextEncoder(release / "tokenizer.json")
    rj = release / "render.json"
    cfg = RenderConfig.from_dict(json.loads(rj.read_text())) if rj.exists() else RenderConfig()
    sess = Session(release / "mayaz_fp32.onnx", threads=threads)
    correct = {}
    for it in items:
        _cool(max_temp)  # before every item: one long item takes seconds and a model runs for minutes
        r = render_item(it, tok, cfg)
        z = sess.logits(collate([r], tok.pad_id))[0][: len(it["options"])]
        correct[it["id"]] = int(it["options"][int(np.argmax(z))]["key"] == it["gold"])
    fam, half = defaultdict(list), defaultdict(list)
    for it in items:
        fam[it["meta"]["family"]].append(correct[it["id"]])
        half[it["meta"]["half"]].append(correct[it["id"]])
    full = proxy_score(items, correct)
    return {"n": len(items), "score": full["score"],
            "score_by_half": {h: proxy_score(items, correct, h)["score"] for h in sorted(half)},
            "score_by_family": {f: v["score"] for f, v in full["by_family"].items()},
            "accuracy": float(np.mean(list(correct.values()))),
            "by_family": {k: float(np.mean(v)) for k, v in sorted(fam.items())},
            "by_half": {k: float(np.mean(v)) for k, v in sorted(half.items())}, "correct": correct}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--proxy", default="data/proxy_dev")
    ap.add_argument("--release", required=True, help="comma-separated release folders; name = parent folder name")
    ap.add_argument("--out", default="runs/proxy_scores")
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--max-temp", type=float, default=68.0)
    a = ap.parse_args()
    items = _items(Path(a.proxy))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for rel in a.release.split(","):
        rel = Path(rel)
        name = rel.parent.name if rel.name.startswith("mayaz-") else rel.name
        dest = out / f"{name}.json"
        if dest.exists():
            continue
        _cool(a.max_temp)
        t = time.time()
        res = {"name": name, "release": str(rel), **score(rel, items, a.threads, a.max_temp)}
        dest.write_text(json.dumps(res))
        print(json.dumps({"name": name, "score": round(res["score"], 4), "accuracy": round(res["accuracy"], 4),
                          "s": round(time.time() - t)}),
              flush=True)


if __name__ == "__main__":
    main()
