"""Stage the 32M RSS bench at 512 positions (engineer decision 2026-10-29, step 1 of the 32M amendment) as the private
CPU kernel mayaz-v2rss32 running kaggle/v2rss32/run_v2rss32.py. No training, no evaluation set.

Usage: python scripts/kaggle_stage_v2rss32.py
Uses the existing private code dataset (src/mayaz); scripts/microbench_onnx.py is inlined into the runner. Then:
       kaggle kernels push -p data/kaggle/v2rss32
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
USER = "oceanhave"
BACKBONE = "jhu-clsp/ettin-encoder-32m"
REVISION = "1b8ba06455dd44f80fc9c1ca9e22806157a57379"  # main on 2026-10-29
PIP = ["onnxruntime==1.23.2", "tokenizers==0.23.3", "onnx==1.19.1"]


def main() -> None:
    job = {"backbone": BACKBONE, "revision": REVISION, "pip": PIP, "positions": "512,1024,1536", "k": "2,20,64",
           "max_tokens": 1536, "runs": 4}
    k = ROOT / "data/kaggle/v2rss32"
    if k.exists():
        shutil.rmtree(k)
    k.mkdir(parents=True)
    runner = (ROOT / "kaggle/v2rss32/run_v2rss32.py").read_text()
    bench = (ROOT / "scripts/microbench_onnx.py").read_text()
    runner = runner.replace("JOB = {}  # replaced by scripts/kaggle_stage_v2rss32.py", f"JOB = {job!r}")
    runner = runner.replace('MICROBENCH = ""  # replaced by scripts/kaggle_stage_v2rss32.py', f"MICROBENCH = {bench!r}")
    (k / "run_v2rss32.py").write_text(runner)
    (k / "kernel-metadata.json").write_text(json.dumps({
        "id": f"{USER}/mayaz-v2rss32", "title": "mayaz-v2rss32", "code_file": "run_v2rss32.py",
        "language": "python", "kernel_type": "script", "is_private": True, "enable_gpu": False,
        "enable_internet": True, "dataset_sources": [f"{USER}/mayaz-v2-code", f"{USER}/mayaz-v2-17m-champion"],
        "competition_sources": [], "kernel_sources": [], "model_sources": []}, indent=1))
    print("staged", k.name)


if __name__ == "__main__":
    main()
