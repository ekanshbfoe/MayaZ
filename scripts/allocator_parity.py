"""Answer parity of ONNX Runtime arena policy P1 against the deployed allocator (32M roadmap 0.4; engineer decision
2026-10-31: P1 becomes the 400 MB server default only if its answers are identical).

Usage: python scripts/allocator_parity.py --release DIR --sets name=FILE[,...] [--max-positions 1536] --out OUT.json
Each item is rendered once as the server renders it (render.json with max_positions replaced) and scored by two
sessions in one process: MAYAZ_ORT_ALLOCATOR=off (deployed) and =p1. Reports per set the argmax agreement, the
share of items with bit-identical logits and the largest |logit difference|. Aggregates only.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np


def sessions(model: Path, setenv=None):
    from mayaz.runtime import Session
    setenv = setenv or os.environ.__setitem__
    setenv("MAYAZ_ORT_ALLOCATOR", "off")
    off = Session(model)
    setenv("MAYAZ_ORT_ALLOCATOR", "p1")
    return off, Session(model)


def compare(items: list[dict], tok, cfg, off, p1) -> dict:
    import importlib.util

    from mayaz.model.render import collate, render_item
    spec = importlib.util.spec_from_file_location("lp", Path(__file__).with_name("length_probe.py"))
    lp = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(lp)
    agree, exact, dmax = [], [], 0.0
    for it in items:
        b = collate([render_item(lp.as_item(it), tok, cfg)], tok.pad_id)
        k = len(it["options"])
        a, c = off.logits(b)[0][:k], p1.logits(b)[0][:k]
        agree.append(int(np.argmax(a) == np.argmax(c)))
        exact.append(int(np.array_equal(a, c)))
        dmax = max(dmax, float(np.max(np.abs(a - c))))
    return {"n": len(items), "argmax_agreement": float(np.mean(agree)), "exact_fraction": float(np.mean(exact)),
            "max_abs_dlogit": dmax}


def main() -> None:
    from mayaz.model.render import RenderConfig, TextEncoder
    ap = argparse.ArgumentParser()
    ap.add_argument("--release", required=True)
    ap.add_argument("--sets", required=True, help="name=FILE[,name=FILE...]")
    ap.add_argument("--max-positions", type=int, default=1536)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rel, t0 = Path(a.release), time.time()
    tok = TextEncoder(rel / "tokenizer.json")
    cfg = RenderConfig.from_dict({**json.loads((rel / "render.json").read_text()), "max_positions": a.max_positions})
    off, p1 = sessions(rel / "mayaz_fp32.onnx")
    sets = {}
    for name, f in (s.split("=", 1) for s in a.sets.split(",")):
        sets[name] = compare([json.loads(x) for x in open(f) if x.strip()], tok, cfg, off, p1)
        print(name, sets[name], flush=True)
    out = {"release": rel.parent.name, "max_positions": a.max_positions, "sets": sets,
           "pass": all(s["argmax_agreement"] == 1.0 for s in sets.values()), "seconds": round(time.time() - t0, 1)}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
