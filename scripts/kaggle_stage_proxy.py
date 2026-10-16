"""Stage the proxy-dev sweep on Kaggle, CPU only (no GPU quota): every V2 run in a model list plus the V1 trio.

Usage: python scripts/kaggle_stage_proxy.py --list runs/proxy_models_ordered.txt [--workers 4]
Builds the private dataset folder data/kaggle/proxy_dev (code/src, code/scripts/proxy_eval.py, proxy/*.jsonl) and the
kernel folder data/kaggle/proxy_sweep (enable_gpu false). V2 runs are read from their training kernels' outputs
(runs/<v2gen_gN|v2train_gN> -> oceanhave/mayaz-v2-<gen|train>-gN), V1 from mayaz-jevbench-input, as served:
fp32 for 17M/32M, int8+embed8 for 68M (server/app/models.json).
Then:  kaggle datasets create|version -p data/kaggle/proxy_dev -r zip
       kaggle kernels push -p data/kaggle/proxy_sweep
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
USER = "oceanhave"
DS = "mayaz-proxy-dev"
PIP = ["onnxruntime==1.23.2", "tokenizers==0.23.3"]
V1 = {"v1-17m": "**/release/mayaz-17m/mayaz_fp32.onnx", "v1-32m": "**/release/mayaz-32m/mayaz_fp32.onnx",
      "v1-68m": "**/release/mayaz-68m/mayaz_int8_embed8.onnx"}


def build_dataset(out: Path) -> None:
    if out.exists():
        shutil.rmtree(out)
    shutil.copytree(ROOT / "src/mayaz", out / "code/src/mayaz", ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    (out / "code/scripts").mkdir(parents=True)
    shutil.copy(ROOT / "scripts/proxy_eval.py", out / "code/scripts/proxy_eval.py")
    (out / "proxy").mkdir()
    for h in ("A", "B"):
        shutil.copy(ROOT / f"data/proxy_dev/proxy_dev_{h}.jsonl", out / f"proxy/proxy_dev_{h}.jsonl")
    (out / "dataset-metadata.json").write_text(json.dumps(
        {"title": "MayaZ proxy dev", "id": f"{USER}/{DS}", "licenses": [{"name": "other"}], "isPrivate": True}))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", default="runs/proxy_models_ordered.txt")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    models, kernels = {}, set()
    for rel in Path(a.list).read_text().strip().split(","):
        m = re.fullmatch(r"runs/v2(gen|train)_(g\d+)/gen/cands/([^/]+)/mayaz-17m", rel)
        if m:
            kernels.add(f"{USER}/mayaz-v2-{m[1]}-{m[2]}")
            models[m[3]] = f"**/gen/cands/{m[3]}/mayaz-17m/mayaz_fp32.onnx"
        elif Path(rel).name not in V1:
            raise SystemExit(f"unknown model path {rel}")
    models.update(V1)
    build_dataset(ROOT / "data/kaggle/proxy_dev")
    k = ROOT / "data/kaggle/proxy_sweep"
    if k.exists():
        shutil.rmtree(k)
    k.mkdir(parents=True)
    job = {"models": models, "pip": PIP, "workers": a.workers}
    runner = (ROOT / "kaggle/proxy/run_proxy.py").read_text()
    (k / "run_proxy.py").write_text(runner.replace("JOB = {}  # replaced by scripts/kaggle_stage_proxy.py",
                                                   f"JOB = {job!r}"))
    (k / "kernel-metadata.json").write_text(json.dumps({
        "id": f"{USER}/mayaz-proxy-sweep", "title": "mayaz-proxy-sweep", "code_file": "run_proxy.py",
        "language": "python", "kernel_type": "script", "is_private": True, "enable_gpu": False, "enable_tpu": False,
        "enable_internet": True, "dataset_sources": [f"{USER}/{DS}", f"{USER}/mayaz-jevbench-input"],
        "competition_sources": [], "kernel_sources": sorted(kernels), "model_sources": []}, indent=1))
    print("staged", k, "| models", len(models), "| kernels", sorted(kernels))


if __name__ == "__main__":
    main()
