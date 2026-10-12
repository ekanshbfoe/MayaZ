"""M4.1 / M4.2: export a checkpoint to ONNX fp32, quantize to weight-only INT8, and run both parity gates.

Usage: python scripts/export_onnx.py --ckpt artifacts/v1_baseline/ckpt_133686.pt --out artifacts/onnx [--n 1000]
Gate items: a bucket-stratified sample of the calib split (held out from training), batch 1, no padding.
  M4.1: ONNX fp32 vs PyTorch fp32: argmax agreement 100%, max |dlogit| < 1e-3
  M4.2: INT8 vs PyTorch: argmax agreement >= 95% overall (hard gate), reported per bucket; vs fp32 ONNX >= 99%
        target; mean |dp(max)| < 0.02; accuracy within 0.5 pt of fp32; file < 150 MB
  --embed4: also INT8 + 4-bit token embeddings (GatherBlockQuantized); --embed8: also INT8 + int8 token embeddings
  with per-row scales (standard ops). Each variant gets the same gates vs torch and vs fp32 ONNX.
Writes <out>/mayaz_fp32.onnx, <out>/mayaz_int8.onnx, [<out>/mayaz_int8_embed{4,8}.onnx], <out>/tokenizer.json,
<out>/export_report.json.
"""
from __future__ import annotations

import argparse
import gc
import json
import shutil
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import onnx
import onnxruntime
import torch

from mayaz.eval.metrics import BUCKETS, bucket_of
from mayaz.export.onnx import OPSET, export_onnx, quantize_embed4, quantize_embed8, quantize_int8
from mayaz.model.decision import HeadConfig, MayaZ
from mayaz.model.encoder import EncoderConfig
from mayaz.model.render import TOKENIZER_PATH, TextEncoder, collate, render_item
from mayaz.runtime import INPUT_NAMES, Session, softmax
from mayaz.train.data import load_items

MB = 1 << 20


def sample(items: list[dict], n: int, seed: int = 0) -> list[dict]:
    """Bucket-stratified: every bucket gets n / 4 items (all of them if it has fewer)."""
    rng = np.random.default_rng(seed)
    by = defaultdict(list)
    for it in items:
        by[bucket_of(len(it["options"]))].append(it)
    out = []
    for b in BUCKETS:
        xs = by[b]
        idx = rng.choice(len(xs), size=min(len(xs), n // len(BUCKETS)), replace=False)
        out += [xs[i] for i in sorted(idx)]
    return out


def compare(ref: list[np.ndarray], new: list[np.ndarray], items: list[dict]) -> dict:
    def block(idx):
        a = [int(ref[i].argmax() == new[i].argmax()) for i in idx]
        pr = [softmax(ref[i]) for i in idx]
        pn = [softmax(new[i]) for i in idx]
        return {"n": len(idx), "argmax_agreement": float(np.mean(a)),
                "max_abs_dlogit": float(max(np.abs(ref[i] - new[i]).max() for i in idx)),
                "mean_abs_dpmax": float(np.mean([abs(p.max() - q[p.argmax()]) for p, q in zip(pr, pn, strict=True)])),
                "acc_ref": float(np.mean([items[i]["options"][int(ref[i].argmax())]["key"] == items[i]["gold"]
                                          for i in idx])),
                "acc_new": float(np.mean([items[i]["options"][int(new[i].argmax())]["key"] == items[i]["gold"]
                                          for i in idx]))}
    by = defaultdict(list)
    for i, it in enumerate(items):
        by[bucket_of(len(it["options"]))].append(i)
    return {"overall": block(range(len(items))), "by_bucket": {b: block(by[b]) for b in BUCKETS if by[b]}}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--items", default="data/mayaz_v1/calib.jsonl")
    ap.add_argument("--out", default="artifacts/onnx")
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--block-size", type=int, default=32)
    ap.add_argument("--embed4", action="store_true", help="also write the INT8 + 4-bit-embedding variant")
    ap.add_argument("--embed4-block", type=int, default=32, help="block size of the 4-bit embedding (16 or 32)")
    ap.add_argument("--embed8", action="store_true", help="also write the INT8 + int8-embedding variant")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    items = sample(load_items(a.items), a.n)
    tok = TextEncoder()
    batches = [collate([render_item(it, tok)]) for it in items]

    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    model = MayaZ(EncoderConfig(**ck["enc_cfg"]), HeadConfig(**ck["head_cfg"])).eval()
    model.load_state_dict(ck["model"])
    n_params = sum(p.numel() for p in model.parameters())
    del ck
    tracer = max((it for it in items if len(it["options"]) >= 3), key=lambda it: len(it["state"]) % 2000)
    fp32_path, int8_path = out / "mayaz_fp32.onnx", out / "mayaz_int8.onnx"
    export_onnx(model, fp32_path, tracer)
    t0 = time.time()
    with torch.no_grad():
        ref = [model(**{k: torch.from_numpy(b[k]) for k in INPUT_NAMES}).numpy()[0] for b in batches]
    t_torch = time.time() - t0
    del model
    gc.collect()

    def run(path):
        s = Session(path, threads=2)
        t = time.time()
        r = [s.logits(b)[0] for b in batches]
        return r, time.time() - t

    f32, t_f32 = run(fp32_path)
    info = quantize_int8(fp32_path, int8_path, block_size=a.block_size)
    i8, t_i8 = run(int8_path)
    paths = [fp32_path, int8_path]
    variants = {}  # name -> (logits, seconds)
    for name, on, fn in (("embed4", a.embed4, lambda s, d: quantize_embed4(s, d, block_size=a.embed4_block)),
                         ("embed8", a.embed8, quantize_embed8)):
        if on:
            vp = out / f"mayaz_int8_{name}.onnx"
            info[name] = fn(int8_path, vp)
            variants[name] = run(vp)
            paths.append(vp)
    shutil.copy(TOKENIZER_PATH, out / "tokenizer.json")

    g1 = compare(ref, f32, items)
    g2 = compare(ref, i8, items)
    g3 = compare(f32, i8, items)
    size = {p.name: round(p.stat().st_size / MB, 1) for p in paths}
    gates = {
        "M4.1 fp32 argmax 100%": g1["overall"]["argmax_agreement"] == 1.0,
        "M4.1 fp32 max|dlogit| < 1e-3": g1["overall"]["max_abs_dlogit"] < 1e-3,
        "M4.2 INT8 vs torch argmax >= 95%": g2["overall"]["argmax_agreement"] >= 0.95,
        "M4.2 INT8 vs fp32 ONNX argmax >= 99% (target)": g3["overall"]["argmax_agreement"] >= 0.99,
        "M4.2 mean|dp(max)| < 0.02": g2["overall"]["mean_abs_dpmax"] < 0.02,
        "M4.2 accuracy within 0.5 pt": abs(g2["overall"]["acc_new"] - g2["overall"]["acc_ref"]) <= 0.005,
        "M4.2 INT8 file < 150 MB": size["mayaz_int8.onnx"] < 150,
    }
    extra = {}
    for name, (lg, _) in variants.items():
        gt, gf = compare(ref, lg, items), compare(f32, lg, items)
        extra.update({f"{name}_vs_torch": gt, f"{name}_vs_fp32": gf})
        gates.update({
            f"{name} vs torch argmax >= 95%": gt["overall"]["argmax_agreement"] >= 0.95,
            f"{name} vs fp32 ONNX argmax >= 99%": gf["overall"]["argmax_agreement"] >= 0.99,
            f"{name} mean|dp(max)| < 0.02": gt["overall"]["mean_abs_dpmax"] < 0.02,
            f"{name} file < 150 MB": size[f"mayaz_int8_{name}.onnx"] < 150,
        })
    rep = {"ckpt": a.ckpt, "params": n_params, "items": a.items, "n": len(items), "opset": OPSET,
           "versions": {"torch": torch.__version__, "onnx": onnx.__version__, "onnxruntime": onnxruntime.__version__},
           "quantizer": info, "size_mb": size,
           "seconds_cpu2": {"torch": round(t_torch, 1), "onnx_fp32": round(t_f32, 1), "onnx_int8": round(t_i8, 1),
                            **{f"onnx_int8_{k}": round(t, 1) for k, (_, t) in variants.items()}},
           "fp32_vs_torch": g1, "int8_vs_torch": g2, "int8_vs_fp32": g3, **extra, "gates": gates}
    (out / "export_report.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps({k: rep[k] for k in ("size_mb", "seconds_cpu2", "gates")}, indent=1))
    for name, g in (("fp32 vs torch", g1), ("int8 vs torch", g2), ("int8 vs fp32", g3),
                    *((k.replace("_", " "), v) for k, v in extra.items())):
        print(name, {b: round(v["argmax_agreement"], 4) for b, v in g["by_bucket"].items()},
              "overall", round(g["overall"]["argmax_agreement"], 4), "max|dlogit|",
              round(g["overall"]["max_abs_dlogit"], 5))


if __name__ == "__main__":
    main()
