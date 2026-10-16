"""Stage the Kaggle job for testing phase 1 (self-run JevBench public items, unofficial).

Usage: python scripts/kaggle_stage_jevbench.py [--jevbench-sha SHA]
Then:  kaggle datasets create|version -p data/kaggle/jevbench_input -r zip
       kaggle kernels push -p data/kaggle/jevbench_kernel
The input dataset (private) holds code/ (src/mayaz, server/app, the two jevbench scripts), release/mayaz-*/ (the
served ONNX of each tier + tokenizer + temperatures, from release/, sha256-checked against SHA256SUMS) and job.json.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
USER = os.environ.get("MAYAZ_KAGGLE_USER", "aclresearch")  # Kaggle account that owns datasets/kernels
SERVED = {"mayaz-17m": "mayaz_fp32.onnx", "mayaz-32m": "mayaz_fp32.onnx", "mayaz-68m": "mayaz_int8_embed8.onnx"}
PIP = ["onnxruntime-gpu==1.23.2", "fastapi==0.141.1", "uvicorn==0.52.4", "tokenizers==0.23.3"]


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--jevbench-sha", default="7625ecb1b075cfe4d09d34141d353325825eea1d")
    a = ap.parse_args()
    ds = ROOT / "data/kaggle/jevbench_input"
    if ds.exists():
        shutil.rmtree(ds)
    ignore = shutil.ignore_patterns("__pycache__", "*.pyc")
    shutil.copytree(ROOT / "src/mayaz", ds / "code/src/mayaz", ignore=ignore)
    shutil.copytree(ROOT / "server/app", ds / "code/server/app", ignore=ignore)
    (ds / "code/scripts").mkdir(parents=True)
    for s in ("jevbench_run.py", "jevbench_report.py"):
        shutil.copy(ROOT / "scripts" / s, ds / "code/scripts" / s)
    served = {}
    for tier, f in SERVED.items():
        src, dst = ROOT / "release" / tier, ds / "release" / tier
        dst.mkdir(parents=True)
        sums = dict(line.split()[::-1] for line in (src / "SHA256SUMS").read_text().splitlines())
        for name in (f, "tokenizer.json", "temperatures.json"):
            shutil.copy(src / name, dst / name)
            if sha256(dst / name) != sums[name]:
                raise SystemExit(f"{tier}/{name}: sha256 differs from release SHA256SUMS")
        served[tier] = {"file": f, "sha256": sums[f]}
    (ds / "job.json").write_text(json.dumps({"label": "Self-run on JevBench public items, unofficial",
                                             "jevbench_sha": a.jevbench_sha, "tiers": list(SERVED),
                                             "settings": ["C", "G"], "pip": PIP, "served": served}, indent=1))
    (ds / "dataset-metadata.json").write_text(json.dumps(
        {"title": "MayaZ JevBench input", "id": f"{USER}/mayaz-jevbench-input", "licenses": [{"name": "other"}],
         "isPrivate": True}))
    k = ROOT / "data/kaggle/jevbench_kernel"
    k.mkdir(parents=True, exist_ok=True)
    shutil.copy(ROOT / "kaggle/jevbench/run_jevbench.py", k)
    (k / "kernel-metadata.json").write_text(json.dumps({
        "id": f"{USER}/mayaz-jevbench-public", "title": "mayaz-jevbench-public", "code_file": "run_jevbench.py",
        "language": "python", "kernel_type": "script", "is_private": True, "enable_gpu": True,
        "enable_internet": True, "dataset_sources": [f"{USER}/mayaz-jevbench-input", f"{USER}/mayaz-v1"],
        "competition_sources": [], "kernel_sources": [], "model_sources": []}, indent=1))
    print(json.dumps(served, indent=1))


if __name__ == "__main__":
    main()
