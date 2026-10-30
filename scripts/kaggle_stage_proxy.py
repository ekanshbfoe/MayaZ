"""Stage the proxy-dev sweep on Kaggle, CPU only (no GPU quota): every V2 run in a model list plus the V1 trio.

Usage: python scripts/kaggle_stage_proxy.py --list runs/proxy_models_ordered.txt [--workers 4] [--shard N]
           [--set proxy|proxy32]
--set proxy32 scores proxy-dev-32 (data/mayaz_v2_32m/proxy_dev_32_{A,B}.jsonl; 32M roadmap D1) instead, through its own
dataset (mayaz-proxy-dev-32), kernels (mayaz-proxy32-sweep[-s<i>]) and shard file (proxy32_shards.json); release
folders may be any tier (gen/cands/<cid>/mayaz-17m or mayaz-32m).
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
USER = os.environ.get("MAYAZ_KAGGLE_USER", "oceanhave")  # Kaggle account that owns datasets/kernels
SETS = {"proxy": {"ds": "mayaz-proxy-dev", "title": "MayaZ proxy dev", "prefix": "proxy_dev", "dir": "data/proxy_dev",
                  "kernel": "mayaz-proxy-sweep", "stage": "proxy_dev", "shards": "proxy_shards.json"},
        "proxy32": {"ds": "mayaz-proxy-dev-32", "title": "MayaZ proxy dev 32", "prefix": "proxy_dev_32",
                    "dir": "data/mayaz_v2_32m", "kernel": "mayaz-proxy32-sweep", "stage": "proxy_dev_32",
                    "shards": "proxy32_shards.json"}}
PIP = ["onnxruntime==1.23.2", "tokenizers==0.23.3"]
V1 = {"v1-17m": "**/release/mayaz-17m/mayaz_fp32.onnx", "v1-32m": "**/release/mayaz-32m/mayaz_fp32.onnx",
      "v1-68m": "**/release/mayaz-68m/mayaz_int8_embed8.onnx"}


def build_dataset(out: Path, st: dict) -> None:
    if out.exists():
        shutil.rmtree(out)
    shutil.copytree(ROOT / "src/mayaz", out / "code/src/mayaz", ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    (out / "code/scripts").mkdir(parents=True)
    shutil.copy(ROOT / "scripts/proxy_eval.py", out / "code/scripts/proxy_eval.py")
    (out / "proxy").mkdir()
    for h in ("A", "B"):
        shutil.copy(ROOT / st["dir"] / f"{st['prefix']}_{h}.jsonl", out / f"proxy/{st['prefix']}_{h}.jsonl")
    (out / "dataset-metadata.json").write_text(json.dumps(
        {"title": st["title"], "id": f"{USER}/{st['ds']}", "licenses": [{"name": "other"}], "isPrivate": True}))


def stage_kernel(k: Path, kid: str, models: dict[str, str], kernels: set[str], workers: int, st: dict) -> None:
    if k.exists():
        shutil.rmtree(k)
    k.mkdir(parents=True)
    job = {"models": models, "pip": PIP, "workers": workers, "prefix": st["prefix"]}
    runner = (ROOT / "kaggle/proxy/run_proxy.py").read_text()
    (k / "run_proxy.py").write_text(runner.replace("JOB = {}  # replaced by scripts/kaggle_stage_proxy.py",
                                                   f"JOB = {job!r}"))
    (k / "kernel-metadata.json").write_text(json.dumps({
        "id": kid, "title": kid.split("/")[1], "code_file": "run_proxy.py",
        "language": "python", "kernel_type": "script", "is_private": True, "enable_gpu": False, "enable_tpu": False,
        "enable_internet": True, "dataset_sources": [f"{USER}/{st['ds']}", f"{USER}/mayaz-jevbench-input"],
        "competition_sources": [], "kernel_sources": sorted(kernels), "model_sources": []}, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", default="runs/proxy_models_ordered.txt")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--shard", type=int, default=0, help="split into N separate CPU kernels")
    ap.add_argument("--set", choices=sorted(SETS), default="proxy")
    a = ap.parse_args()
    st = SETS[a.set]
    models, source = {}, {}
    for rel in Path(a.list).read_text().strip().split(","):
        m = re.fullmatch(r"runs/v2(gen|train)_(g[\w-]+)/gen/cands/([^/]+)/(mayaz-\d+m)", rel)
        if m:
            source[m[3]] = f"{USER}/mayaz-v2-{m[1]}-{m[2]}"
            models[m[3]] = f"**/gen/cands/{m[3]}/{m[4]}/mayaz_fp32.onnx"
        elif Path(rel).name in V1:
            models[Path(rel).name] = V1[Path(rel).name]
        else:
            raise SystemExit(f"unknown model path {rel}")
    for name, pat in V1.items():
        models.setdefault(name, pat)
    build_dataset(ROOT / "data/kaggle" / st["stage"], st)
    sweep = st["kernel"].removeprefix("mayaz-").replace("-", "_")
    if not a.shard:
        stage_kernel(ROOT / f"data/kaggle/{sweep}", f"{USER}/{st['kernel']}", models, set(source.values()),
                     a.workers, st)
        print(f"staged data/kaggle/{sweep} | models", len(models))
        return
    names = list(models)
    shards = {}
    for i in range(a.shard):
        part = names[i::a.shard]
        kid = f"{USER}/{st['kernel']}-s{i}"
        stage_kernel(ROOT / f"data/kaggle/{sweep}_s{i}", kid, {n: models[n] for n in part},
                     {source[n] for n in part if n in source}, a.workers, st)
        shards[kid] = part
        print(f"staged data/kaggle/{sweep}_s{i} | {kid} | models {len(part)}")
    (ROOT / "data/kaggle" / st["shards"]).write_text(json.dumps(shards, indent=1))


if __name__ == "__main__":
    main()
