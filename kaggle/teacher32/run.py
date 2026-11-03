"""Kaggle 2x T4 kernel: one Gen 4 teacher over one item set (scripts/kaggle_stage_teacher32.py stages it).

Installs the Phase 1b vLLM stack in its own uv venv (the image's torch stays untouched), downloads the pinned AWQ
teacher to /tmp, copies the shipped code (score.py, letters.py) from the input dataset and runs score.py with
tensor-parallel 2 over both T4s. Every log is streamed into /kaggle/working, so a failed step still leaves its log.
Weights and the venv live in /tmp, never in the output.
"""
from __future__ import annotations

import glob
import json
import os
import shutil
import subprocess
import time

JOB = {}  # replaced by scripts/kaggle_stage_teacher32.py
OUT = "/kaggle/working"
T0 = time.time()


def sh(name: str, cmd: str, env: dict | None = None) -> int:
    print(f"[run] {time.time() - T0:6.0f}s {name}: {cmd}", flush=True)
    with open(f"{OUT}/{name}.log", "w") as f:
        rc = subprocess.run(cmd, shell=True, stdout=f, stderr=subprocess.STDOUT,
                            env={**os.environ, **(env or {})}).returncode
    print(f"[run] {name} rc={rc}\n" + open(f"{OUT}/{name}.log").read()[-3000:], flush=True)
    return rc


def main() -> None:
    os.makedirs(OUT, exist_ok=True)
    sh("env", "nvidia-smi; df -h /tmp /kaggle/working; free -g")
    inp = os.path.dirname(glob.glob("/kaggle/input/**/teacher32_marker.json", recursive=True)[0])
    code = "/tmp/t32code"
    shutil.copytree(f"{inp}/code", code, dirs_exist_ok=True)
    v, m = JOB["venv"], JOB["model"]
    rc = sh("install", f"pip install -q uv && uv venv -q -p {v['python']} /tmp/vllm && "
                       f"uv pip install -q -p /tmp/vllm/bin/python vllm=={v['vllm']} {' '.join(v['extra'])}")
    rc = rc or sh("download", f"/tmp/vllm/bin/python -c \"from huggingface_hub import snapshot_download; "
                              f"snapshot_download('{m['repo']}', revision='{m['revision']}', local_dir='/tmp/model')\""
                              f" && du -sh /tmp/model")
    gpu = subprocess.Popen(f"nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used --format=csv -l 30 "
                           f"> {OUT}/gpu_util.csv", shell=True)
    rc = rc or sh("score", f"/tmp/vllm/bin/python -u {code}/score.py --items {inp}/{JOB['items']} --model /tmp/model "
                           f"--work {OUT}/{JOB['name']} --tp 2 --max-len {JOB['max_len']} --limit {JOB['limit']}",
                  {"VLLM_WORKER_MULTIPROC_METHOD": "spawn", "TOKENIZERS_PARALLELISM": "false"})
    gpu.terminate()
    json.dump({"job": JOB, "rc": rc, "wall_s": round(time.time() - T0)}, open(f"{OUT}/run.json", "w"), indent=1)
    if rc:
        raise SystemExit(rc)


if __name__ == "__main__":
    main()
