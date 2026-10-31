"""Length probe (32M roadmap §4.1 step 1; Fable G32-1 G9): score released models at several serving lengths on CPU.

Usage: python scripts/length_probe.py --release DIR[,DIR...] --sets name=FILE[,name=FILE...] --out OUT.json
           [--lengths 512,1024,1536] [--workers 4] [--ep cpu|cuda] [--gpus 2]
The serving length L is render.json max_positions (the state's position span). max_tokens stays as shipped (1,536,
the memory gate's length) for L up to it; above it (the ceiling probe, 2,048+) max_tokens = L + (shipped max_tokens
- shipped max_positions), so the options keep the room beside the state they have at 512 (render_for). --ep cuda
scores on GPU (onnxruntime-gpu), worker i on device i mod --gpus; the run fails if CUDA is not the provider used.
Each release is rendered exactly as the server renders it, with only the length fields replaced. An item whose
rendered input is identical at two lengths is scored once (the logits cannot differ), so
only items whose state is cut at the shorter length cost extra time. Items may be MayaZ items (options with "text")
or Gate 1 / diagnose items (options with "description", rendered through option_text as scripts/v2diag_evaluate.py
does). Writes aggregates only: per release, set and length the accuracy over all items and over the "long" items
(state longer at the largest length than at the smallest), Gate 1 needle accuracy by depth, and the seed means with
the paired long-item gain of each length over the smallest. Sets the serving cap L_quality (§0.6) by the rule
recorded in its amendment; this script only measures.
"""
from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np


def as_item(it: dict) -> dict:
    """A MayaZ item as render_item takes it (Gate 1 suites carry option descriptions, not rendered text)."""
    if all("text" in o for o in it["options"]):
        return it
    from mayaz.text import option_text
    return {**it, "options": [{"key": o["key"], "text": option_text(it["type"], o["key"], o.get("description"))}
                              for o in it["options"]]}


def depth_bin(it: dict) -> str | None:
    d = (it.get("meta") or {}).get("depth")
    return None if d is None else "first_third" if d < 1 / 3 else "middle" if d < 2 / 3 else "last_third"


def probe(items: list[dict], tok, cfgs: dict[int, object], logits) -> dict[int, dict[str, tuple[int, int]]]:
    """length -> item id -> (correct, state_len). `logits(rendered) -> np.ndarray` over the item's options."""
    from mayaz.model.render import render_item
    out = {L: {} for L in cfgs}
    for it in items:
        prev = None
        for L in sorted(cfgs):
            r = render_item(as_item(it), tok, cfgs[L])
            key = (tuple(r.input_ids), tuple(r.position_ids))
            if prev is None or key != prev[0]:
                z = np.asarray(logits(r))[: len(it["options"])]
                prev = (key, int(it["options"][int(np.argmax(z))]["key"] == it["gold"]))
            out[L][it["id"]] = (prev[1], r.state_len)
    return out


def summarize(sets: dict[str, list[dict]], res: dict[str, dict[int, dict]]) -> dict:
    out = {}
    for name, items in sets.items():
        per = res[name]
        lo, hi = min(per), max(per)
        long_ids = [it["id"] for it in items if per[hi][it["id"]][1] > per[lo][it["id"]][1]]
        s = {"n": len(items), "n_long": len(long_ids), "by_length": {}}
        for L in sorted(per):
            acc = float(np.mean([per[L][i][0] for i in per[L]]))
            la = float(np.mean([per[L][i][0] for i in long_ids])) if long_ids else None
            row = {"accuracy": acc, "long_accuracy": la}
            bins = {}
            for it in items:
                if (b := depth_bin(it)) is not None:
                    bins.setdefault(b, []).append(per[L][it["id"]][0])
            if bins:
                row["accuracy_by_depth"] = {b: float(np.mean(v)) for b, v in sorted(bins.items())}
            s["by_length"][str(L)] = row
        out[name] = s
    return out


def render_for(base: dict, L: int) -> dict:
    """The shipped render config served at max_positions L (max_tokens widened only above the shipped total)."""
    cfg = {**base, "max_positions": L}
    if L > base["max_tokens"]:
        cfg["max_tokens"] = L + base["max_tokens"] - base["max_positions"]
    return cfg


def providers(ep: str, worker: int, gpus: int = 2) -> list:
    if ep == "cpu":
        return ["CPUExecutionProvider"]
    return [("CUDAExecutionProvider", {"device_id": worker % gpus}), "CPUExecutionProvider"]


def _run(job: tuple) -> dict:
    from mayaz.model.render import RenderConfig, TextEncoder, collate
    from mayaz.runtime import Session
    rel, set_files, lengths, threads, ep, worker, gpus = job
    rel = Path(rel)
    t0 = time.time()
    tok = TextEncoder(rel / "tokenizer.json")
    base = json.loads((rel / "render.json").read_text())
    cfgs = {L: RenderConfig.from_dict(render_for(base, L)) for L in lengths}
    sess = Session(rel / "mayaz_fp32.onnx", threads=threads, providers=providers(ep, worker, gpus))
    if ep == "cuda" and sess.provider != "CUDAExecutionProvider":
        raise SystemExit(f"CUDA requested but the session runs on {sess.provider}")
    sets = {n: [json.loads(x) for x in open(p) if x.strip()] for n, p in set_files.items()}
    res = {n: probe(items, tok, cfgs, lambda r: sess.logits(collate([r], tok.pad_id))[0]) for n, items in sets.items()}
    return {"release": rel.parent.name, "render": base, "ep": sess.provider,
            "render_by_length": {str(L): render_for(base, L) for L in lengths}, "seconds": round(time.time() - t0, 1),
            "sets": summarize(sets, res)}


def aggregate(runs: list[dict], lengths: list[int]) -> dict:
    """Seed means per set and length, and the paired long-item gain of each length over the smallest."""
    lo, out = min(lengths), {}
    for name in runs[0]["sets"]:
        rows = {}
        for L in lengths:
            acc = [r["sets"][name]["by_length"][str(L)]["accuracy"] for r in runs]
            la = [r["sets"][name]["by_length"][str(L)]["long_accuracy"] for r in runs]
            row = {"accuracy": float(np.mean(acc)), "accuracy_seeds": acc}
            if None not in la:
                gain = [a - b for a, b in zip(la, [r["sets"][name]["by_length"][str(lo)]["long_accuracy"]
                                                   for r in runs], strict=True)]
                row |= {"long_accuracy": float(np.mean(la)), "long_gain_vs_min": float(np.mean(gain)),
                        "long_gain_seeds": gain,
                        "long_gain_se": float(np.std(gain, ddof=1) / np.sqrt(len(gain))) if len(gain) > 1 else None}
            rows[str(L)] = row
        out[name] = {"n": runs[0]["sets"][name]["n"], "n_long": runs[0]["sets"][name]["n_long"], "by_length": rows}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--release", required=True, help="comma-separated release folders (<cid>/<tier>)")
    ap.add_argument("--sets", required=True, help="name=FILE[,name=FILE...]")
    ap.add_argument("--lengths", default="512,1024,1536")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--ep", choices=("cpu", "cuda"), default="cpu")
    ap.add_argument("--gpus", type=int, default=2)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    lengths = sorted(int(x) for x in a.lengths.split(","))
    set_files = dict(s.split("=", 1) for s in a.sets.split(","))
    jobs = [(r, set_files, lengths, a.threads, a.ep, i, a.gpus) for i, r in enumerate(a.release.split(","))]
    with ProcessPoolExecutor(max_workers=min(a.workers, len(jobs))) as ex:
        runs = list(ex.map(_run, jobs))
    out = {"lengths": lengths, "length_knob": "render.json max_positions (max_tokens per render_for)", "ep": a.ep,
           "sets": set_files, "runs": runs, "mean": aggregate(runs, lengths)}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1))
    print(json.dumps(out["mean"], indent=1))


if __name__ == "__main__":
    main()
