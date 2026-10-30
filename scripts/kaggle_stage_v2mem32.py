"""Stage the 32M Phase 0 memory bench (doc/V2_32M_ROADMAP.md 0.1 / 0.3 / 0.5) as the private CPU kernel
mayaz-v2mem32 running kaggle/v2mem32/run_v2mem32.py. No training, no evaluation set.

Usage: python scripts/kaggle_stage_v2mem32.py
Rebuilds the private code dataset (src with the chunked-attention path) as kaggle_stage_v2gate.py --code does. Then:
       kaggle datasets version -p data/kaggle/v2_code -r zip -m MSG
       kaggle kernels push -p data/kaggle/v2mem32
"""
from __future__ import annotations

import importlib.util
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
USER = "oceanhave"
BACKBONE = "jhu-clsp/ettin-encoder-32m"
REVISION = "1b8ba06455dd44f80fc9c1ca9e22806157a57379"
PIP = ["onnxruntime==1.23.2", "tokenizers==0.23.3", "onnx==1.19.1"]
# sequence lengths ~165, 293, 421, 549, ~770, ~1,070, 1,213, ~1,440, 1,536
CELLS = "128:2,256:2,384:2,512:2,512:8,512:16,512:20,512:26,512:64"
VARIANTS = ["dense_fp32", "c64_fp32", "c128_fp32", "c256_fp32", "c128_int8", "c128_int8_embed8"]


def main() -> None:
    spec = importlib.util.spec_from_file_location("gate", ROOT / "scripts/kaggle_stage_v2gate.py")
    gate = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gate)
    gate.build_code(ROOT / "data/kaggle/v2_code")
    job = {"backbone": BACKBONE, "revision": REVISION, "pip": PIP, "chunks": [64, 128, 256], "cells": CELLS,
           "variants": VARIANTS, "runs": 4}
    k = ROOT / "data/kaggle/v2mem32"
    if k.exists():
        shutil.rmtree(k)
    k.mkdir(parents=True)
    runner = (ROOT / "kaggle/v2mem32/run_v2mem32.py").read_text()
    runner = runner.replace("JOB = {}  # replaced by scripts/kaggle_stage_v2mem32.py", f"JOB = {job!r}")
    runner = runner.replace('MICROBENCH = ""  # replaced by scripts/kaggle_stage_v2mem32.py',
                            f"MICROBENCH = {(ROOT / 'scripts/microbench_onnx.py').read_text()!r}")
    (k / "run_v2mem32.py").write_text(runner)
    (k / "kernel-metadata.json").write_text(json.dumps({
        "id": f"{USER}/mayaz-v2mem32", "title": "mayaz-v2mem32", "code_file": "run_v2mem32.py",
        "language": "python", "kernel_type": "script", "is_private": True, "enable_gpu": False,
        "enable_internet": True, "dataset_sources": [f"{USER}/mayaz-v2-code"],
        "competition_sources": [], "kernel_sources": [], "model_sources": []}, indent=1))
    print("staged", k.name)


if __name__ == "__main__":
    main()
