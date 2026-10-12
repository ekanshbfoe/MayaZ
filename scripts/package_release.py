"""Family step 7: build the open release folders release/mayaz-{17m,32m,68m}/ (private until the user approves).

Usage: python scripts/package_release.py --spec doc/release/family.json [--out release]
The spec lists, per tier: ckpt (torch), onnx {fp32, int8, embed8?}, temperatures, the served variant, and the
metrics / bench JSON files the model card quotes. Each folder gets:
  model.safetensors + config.json   weights without pickle (loadable with mayaz.model.decision.MayaZ)
  mayaz_fp32.onnx, mayaz_int8.onnx[, mayaz_int8_embed8.onnx], tokenizer.json, temperatures.json
  README.md (model card), LICENSE (MIT), SHA256SUMS
Audit (fails the build): no file may contain an eval-only non-commercial dataset name except in the fixed phrase
EVAL_ONLY_NOTE, and no data files (*.jsonl) are packaged.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
from dataclasses import asdict
from pathlib import Path

import torch
from safetensors.torch import save_file

from mayaz.model.render import DEFAULT_RENDER, TOKENIZER_PATH

ROOT = Path(__file__).resolve().parents[1]
EVAL_ONLY = ("ag_news", "ag news", "sst5", "sst-5", "dair_emotion", "dair emotion", "dair-ai")
EVAL_ONLY_NOTE = "Some evaluation sets with non-commercial licences were used for private evaluation only."


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def audit(folder: Path) -> None:
    if list(folder.rglob("*.jsonl")):
        raise SystemExit(f"{folder}: data files must not be released")
    for p in folder.rglob("*"):
        if p.suffix in (".md", ".json", ".txt"):
            text = p.read_text(encoding="utf-8").replace(EVAL_ONLY_NOTE, "").lower()
            hits = [n for n in EVAL_ONLY if re.search(rf"\b{re.escape(n)}\b", text)]
            if hits:
                raise SystemExit(f"{p}: names eval-only sets {hits}")


def card(tier: str, spec: dict, cfg: dict) -> str:
    m = spec.get("metrics", {})
    rows = "\n".join(f"| {k} | {v} |" for k, v in m.items())
    b = spec.get("bench", {})
    bench = "\n".join(f"| {k} | {v} |" for k, v in b.items())
    return f"""---
license: mit
language: en
tags: [decision, classification, onnx, modernbert, ettin]
base_model: {cfg['backbone']}
---

# MayaZ-{tier.split('-')[1].upper()}

A small decision model: given a state (text or JSON), a question and 2–256 options, it returns a calibrated
probability for every option. One encoder pass scores all options side by side (parallel option layout, shared
position ids), so option order does not matter (shuffle flips ≈ 0.01–0.03%).

- Backbone: `{cfg['backbone']}` (MIT), {cfg['params']:,} parameters in total (encoder + MayaZ decision head).
- Role in the family: {spec['role']}
- Served variant on CPU: `{spec['served']}`.

## Results

| metric | value |
|---|---|
{rows}

## Speed and memory (0.1 vCPU, 512 MB, one thread)

| metric | value |
|---|---|
{bench}

## Files

| file | use |
|---|---|
| `model.safetensors`, `config.json` | PyTorch weights (`mayaz.model.decision.MayaZ`) for fine-tuning |
| `mayaz_fp32.onnx` | exact ONNX export (opset 17) |
| `mayaz_int8.onnx` | weight-only INT8 (MatMulNBits, 8-bit, block 32) |
| `mayaz_int8_embed8.onnx` | INT8 + int8 token embeddings (where it passed the parity gates) |
| `tokenizer.json`, `temperatures.json` | tokenizer; per (type × option-count bucket) temperatures |

Inputs and the exact rendering live in the MayaZ repository (`src/mayaz/model/render.py`, and `web/` for the
browser). Run on a server with the FastAPI app (`server/`), or in the browser with ONNX Runtime Web (`web/`).

## Limits

{spec.get('limits', '')}

## Training data and licence

Trained by soft-label distillation on permissively licensed public datasets rendered as decision items, with soft
labels from open-weight teachers (Apache-2.0). {EVAL_ONLY_NOTE} Weights and code: MIT.
"""


def build(tier: str, spec: dict, out: Path) -> dict:
    d = out / tier
    if d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True)
    ck = torch.load(ROOT / spec["ckpt"], map_location="cpu", weights_only=False)
    save_file({k: v.contiguous() for k, v in ck["model"].items()}, str(d / "model.safetensors"))
    params = sum(v.numel() for v in ck["model"].values())
    cfg = {"tier": tier, "backbone": spec["backbone"], "params": params, "enc_cfg": ck["enc_cfg"],
           "head_cfg": ck["head_cfg"], "render": asdict(DEFAULT_RENDER)}
    (d / "config.json").write_text(json.dumps(cfg, indent=1))
    for name, src in spec["onnx"].items():
        shutil.copy(ROOT / src, d / f"mayaz_{name}.onnx")
    shutil.copy(TOKENIZER_PATH, d / "tokenizer.json")
    shutil.copy(ROOT / spec["temperatures"], d / "temperatures.json")
    shutil.copy(ROOT / "LICENSE", d / "LICENSE")
    (d / "README.md").write_text(card(tier, spec, cfg))
    audit(d)
    sums = {p.name: sha256(p) for p in sorted(d.iterdir()) if p.name != "SHA256SUMS"}
    (d / "SHA256SUMS").write_text("".join(f"{h}  {n}\n" for n, h in sums.items()))
    return {"tier": tier, "params": params, "files": {n: round((d / n).stat().st_size / 2**20, 1) for n in sums}}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", default="doc/release/family.json")
    ap.add_argument("--out", default="release")
    a = ap.parse_args()
    spec = json.loads((ROOT / a.spec).read_text())
    res = [build(t, s, ROOT / a.out) for t, s in spec["tiers"].items()]
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
