"""Score released models on the proxy dev set (Phase 0.4): per-item correctness through the served ONNX path.

Usage: python scripts/proxy_eval.py --proxy data/proxy_dev --release DIR[,DIR...] --out runs/proxy_scores
       python scripts/proxy_eval.py --proxy data/proxy_dev --rescore runs/proxy_scores_r2
       python scripts/proxy_eval.py --proxy data/yesno_dev --prefix yesno_dev --release DIR --out runs/yesno_scores
           [--threads 1] [--max-temp 68]
Each release DIR holds mayaz_fp32.onnx, tokenizer.json and (V2) render.json, like the server's tier folder. The item
is rendered exactly as the server renders it (render.json when present, else the V1 default), argmax of the logits
is the prediction (temperatures do not change argmax). K is at most 8 in the proxy, so no tournament is involved.
Writes OUT/<name>.json: {"name", "n", "score", "score_by_half", "score_all", "score_all_by_half", "score_by_family",
"accuracy", "by_family", "by_half", "correct": {item_id: 0/1}}. "score" (mayaz.proxy.selection_score: routing, intent,
ordinal, multi-hop only, Gate 0.4 option 1) is the selection number; the all-family score (yes/no families by balanced
accuracy, Fable Q2), per-family scores and plain accuracy are diagnostics. --rescore DIR recomputes them in place.
Models already scored are skipped; before every item the run pauses while the CPU is at or above --max-temp degrees C.
"""
from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from mayaz.model.render import RenderConfig, TextEncoder, collate, render_item
from mayaz.proxy import SELECTION_FAMILIES, proxy_score, selection_score
from mayaz.runtime import Session


def _items(proxy: Path, prefix: str = "proxy_dev") -> list[dict]:
    return [json.loads(x) for h in ("A", "B") for x in open(proxy / f"{prefix}_{h}.jsonl") if x.strip()]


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
    return {"n": len(items), **scores(items, correct, sorted(half)),
            "accuracy": float(np.mean(list(correct.values()))),
            "by_family": {k: float(np.mean(v)) for k, v in sorted(fam.items())},
            "by_half": {k: float(np.mean(v)) for k, v in sorted(half.items())}, "correct": correct}


def scores(items: list[dict], correct: dict[str, int], halves: list[str]) -> dict:
    """Selection score (SELECTION_FAMILIES, Gate 0.4 option 1) plus all-family and per-family diagnostics."""
    full = proxy_score(items, correct)
    return {"score": selection_score(items, correct)["score"], "selection_families": list(SELECTION_FAMILIES),
            "score_by_half": {h: selection_score(items, correct, h)["score"] for h in halves},
            "score_all": full["score"],
            "score_all_by_half": {h: proxy_score(items, correct, h)["score"] for h in halves},
            "score_by_family": {f: v["score"] for f, v in full["by_family"].items()}}


def rescore(items: list[dict], folder: Path) -> int:
    """Recompute the score fields of existing OUT/<name>.json files from their per-item correctness."""
    n = 0
    for p in sorted(folder.glob("*.json")):
        d = json.loads(p.read_text())
        if "correct" not in d:
            continue
        d.update(scores(items, d["correct"], sorted({it["meta"]["half"] for it in items})))
        p.write_text(json.dumps(d))
        n += 1
    return n


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--proxy", default="data/proxy_dev")
    ap.add_argument("--release", help="comma-separated release folders; name = parent folder name")
    ap.add_argument("--rescore", help="recompute the score fields of the score files in this folder, then exit")
    ap.add_argument("--out", default="runs/proxy_scores")
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--max-temp", type=float, default=68.0)
    ap.add_argument("--prefix", default="proxy_dev", help="item files PROXY/<prefix>_{A,B}.jsonl (yesno_dev: the "
                                                          "yes/no dev set, scored by score_all)")
    a = ap.parse_args()
    items = _items(Path(a.proxy), a.prefix)
    if a.rescore:
        print(json.dumps({"rescored": rescore(items, Path(a.rescore))}))
        return
    if not a.release:
        raise SystemExit("--release or --rescore is required")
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
