"""Export a soup checkpoint (scripts/soup_v2.py soup.pt) as a served release folder, exactly as run_v2_candidates.py
exports a trained candidate: fp32 ONNX, a 200-item PyTorch/ONNX parity check on calib-dev, per type x bucket
temperatures fitted on calib-dev ONNX logits, render.json and the tokenizer (engineer request 2026-10-29: the g20
greedy soup). Runs on a Kaggle CPU kernel (kaggle/v2soup).

Usage: python scripts/soup_release.py --soup DIR/soup.pt --calib-dev FILE --out DIR/mayaz-17m
Writes OUT/{mayaz_fp32.onnx, temperatures.json, render.json, tokenizer.json, parity.json}; exits 1 if parity fails.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import torch

from mayaz.eval.calibration import fit_temperatures
from mayaz.export.onnx import export_onnx
from mayaz.model.decision import HeadConfig, MayaZ
from mayaz.model.encoder import EncoderConfig
from mayaz.model.render import TOKENIZER_PATH, RenderConfig, TextEncoder, collate, render_item
from mayaz.runtime import Session
from mayaz.train.data import load_items

PARITY_N = 200  # = run_v2_candidates.PARITY_N


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--soup", required=True)
    ap.add_argument("--calib-dev", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    ck = torch.load(a.soup, map_location="cpu", weights_only=False)
    model = MayaZ(EncoderConfig(**ck["enc_cfg"]), HeadConfig(**ck["head_cfg"]))
    model.load_state_dict(ck["model"])
    model = model.float().eval()
    rcfg, tok = RenderConfig.from_dict(ck.get("render")), TextEncoder()
    dev = load_items(a.calib_dev)
    rel = Path(a.out)
    rel.mkdir(parents=True, exist_ok=True)
    export_onnx(model, rel / "mayaz_fp32.onnx", next(it for it in dev if len(it["options"]) >= 3))
    sess = Session(rel / "mayaz_fp32.onnx", threads=2)
    agree, dmax = 0, 0.0
    with torch.no_grad():
        for it in dev[:PARITY_N]:
            b = collate([render_item(it, tok, rcfg)])
            zo = sess.logits(b)[0]
            zt = model(**{k: torch.from_numpy(v) for k, v in b.items()})[0].numpy()
            agree += int(zo.argmax() == zt.argmax())
            dmax = max(dmax, float(np.abs(zo - zt).max()))
    parity = {"n": PARITY_N, "argmax_agreement": agree / PARITY_N, "max_abs_dlogit": dmax, "soup": ck.get("soup")}
    (rel / "parity.json").write_text(json.dumps(parity, indent=1))
    print(json.dumps(parity), flush=True)
    if not (agree == PARITY_N and dmax < 1e-3):
        sys.exit("soup ONNX parity failed")
    z = [sess.logits(collate([render_item(it, tok, rcfg)]))[0] for it in dev]
    gold = [[o["key"] for o in it["options"]].index(it["gold"]) for it in dev]
    temps = fit_temperatures([it["type"] for it in dev], z, gold)
    temps["fitted_on"] = {"model": "mayaz_fp32.onnx", "items": "calib_dev.jsonl", "n": len(dev)}
    (rel / "temperatures.json").write_text(json.dumps(temps, indent=1))
    (rel / "render.json").write_text(json.dumps(rcfg.to_dict(), indent=1))
    shutil.copy(TOKENIZER_PATH, rel / "tokenizer.json")


if __name__ == "__main__":
    main()
