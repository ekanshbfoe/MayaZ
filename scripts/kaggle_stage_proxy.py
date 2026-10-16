"""Stage the proxy-dev sweep on Kaggle, CPU only (no GPU quota): every V2 run in a model list plus the V1 trio.

Usage: python scripts/kaggle_stage_proxy.py --list runs/proxy_models_ordered.txt [--workers 4] [--shard N]
Builds the private dataset folder data/kaggle/proxy_dev (code/src, code/scripts/proxy_eval.py, proxy/*.jsonl) and the
kernel folder data/kaggle/proxy_sweep (enable_gpu false). --shard N: N separate CPU kernels instead,
data/kaggle/proxy_sweep_s<i> -> <user>/mayaz-proxy-sweep-s<i>, models dealt round-robin in list order (so the
larger V1 models land in different shards), each attaching only the training kernels its models come from; the
assignment is written to data/kaggle/proxy_shards.json for scripts/merge_proxy_shards.py. V2 runs are read from their
training kernels' outputs (runs/<v2gen_gN|v2train_gN> -> <user>/mayaz-v2-<gen|train>-gN), V1 from mayaz-jevbench-
input, as served: fp32 for 17M/32M, int8+embed8 for 68M (server/app/models.json).
Then:  kaggle datasets create|version -p data/kaggle/proxy_dev -r zip
       kaggle kernels push -p data/kaggle/proxy_sweep      (or each data/kaggle/proxy_sweep_s<i>)
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
USER = os.environ.get("MAYAZ_KAGGLE_USER", "aclresearch")  # Kaggle account that owns datasets/kernels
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


def stage_kernel(k: Path, kid: str, models: dict[str, str], kernels: set[str], workers: int) -> None:
    if k.exists():
        shutil.rmtree(k)
    k.mkdir(parents=True)
    job = {"models": models, "pip": PIP, "workers": workers}
    runner = (ROOT / "kaggle/proxy/run_proxy.py").read_text()
    (k / "run_proxy.py").write_text(runner.replace("JOB = {}  # replaced by scripts/kaggle_stage_proxy.py",
                                                   f"JOB = {job!r}"))
    (k / "kernel-metadata.json").write_text(json.dumps({
        "id": kid, "title": kid.split("/")[1], "code_file": "run_proxy.py",
        "language": "python", "kernel_type": "script", "is_private": True, "enable_gpu": False, "enable_tpu": False,
        "enable_internet": True, "dataset_sources": [f"{USER}/{DS}", f"{USER}/mayaz-jevbench-input"],
        "competition_sources": [], "kernel_sources": sorted(kernels), "model_sources": []}, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", default="runs/proxy_models_ordered.txt")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--shard", type=int, default=0, help="split into N separate CPU kernels")
    a = ap.parse_args()
    models, source = {}, {}
    for rel in Path(a.list).read_text().strip().split(","):
        m = re.fullmatch(r"runs/v2(gen|train)_(g\d+)/gen/cands/([^/]+)/mayaz-17m", rel)
        if m:
            source[m[3]] = f"{USER}/mayaz-v2-{m[1]}-{m[2]}"
            models[m[3]] = f"**/gen/cands/{m[3]}/mayaz-17m/mayaz_fp32.onnx"
        elif Path(rel).name in V1:
            models[Path(rel).name] = V1[Path(rel).name]
        else:
            raise SystemExit(f"unknown model path {rel}")
    for name, pat in V1.items():
        models.setdefault(name, pat)
    build_dataset(ROOT / "data/kaggle/proxy_dev")
    if not a.shard:
        stage_kernel(ROOT / "data/kaggle/proxy_sweep", f"{USER}/mayaz-proxy-sweep", models, set(source.values()),
                     a.workers)
        print("staged data/kaggle/proxy_sweep | models", len(models))
        return
    names = list(models)
    shards = {}
    for i in range(a.shard):
        part = names[i::a.shard]
        kid = f"{USER}/mayaz-proxy-sweep-s{i}"
        stage_kernel(ROOT / f"data/kaggle/proxy_sweep_s{i}", kid, {n: models[n] for n in part},
                     {source[n] for n in part if n in source}, a.workers)
        shards[kid] = part
        print(f"staged data/kaggle/proxy_sweep_s{i} | {kid} | models {len(part)}")
    (ROOT / "data/kaggle/proxy_shards.json").write_text(json.dumps(shards, indent=1))


if __name__ == "__main__":
    main()
