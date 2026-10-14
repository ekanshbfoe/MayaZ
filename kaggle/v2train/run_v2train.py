"""Kaggle job (GPU): one V2 generation of 17M candidates (scripts/run_v2_candidates.py), Step 0 for every one.

The stager writes JOB at the top of this file. Inputs: private datasets mayaz-v2-code (code/) and mayaz-v2-17m-data
(train.jsonl, calib_dev.jsonl). Pre-flight: GPU and renderer/loss/aux tests, then a 30-step smoke candidate through
the full train -> ONNX -> parity -> temperatures path; any failure stops the job before the generation runs.
Outputs (/kaggle/working): gen/cands/<cid>/{mayaz-17m/, ckpt.pt, train_summary.json}, gen/generation.json, logs.
"""
import glob
import json
import os
import shutil
import subprocess
import sys
import time

JOB = {}  # replaced by scripts/kaggle_stage_v2train.py
T0 = time.time()
WORK = "/kaggle/working"
CODE = "/kaggle/temp/mayaz"


def log(*a):
    print(f"[v2train] [{time.time() - T0:7.0f}s]", *a, flush=True)


def sh(cmd, logfile):
    log("$", cmd)
    with open(logfile, "a") as f:
        p = subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for line in p.stdout:
            print(line, end="", flush=True)
            f.write(line)
        p.wait()
    if p.returncode:
        raise SystemExit(f"command failed ({p.returncode}): {cmd}")


src = os.path.dirname(os.path.dirname(glob.glob("/kaggle/input/**/scripts/run_v2_candidates.py", recursive=True)[0]))
shutil.copytree(src, CODE, dirs_exist_ok=True)
data = os.path.dirname(glob.glob("/kaggle/input/**/v2_17m_report.json", recursive=True)[0])
os.environ.update({"PYTHONPATH": f"{CODE}/src:{CODE}/server:{CODE}", "PYTHONDONTWRITEBYTECODE": "1"})
log("job", JOB, "| code", src, "| data", data)
pre = f"{WORK}/preflight.log"
sh("nvidia-smi --query-gpu=name,memory.total --format=csv", pre)
sh(f"{sys.executable} -m pip install -q tokenizers==0.23.3 onnxruntime==1.23.2 pytest==9.1.1 onnx", pre)
sh(f"cd {CODE} && {sys.executable} -m pytest -q -p no:cacheprovider -m gpu tests/model tests/train", pre)
sh(f"cd {CODE} && {sys.executable} -m pytest -q -p no:cacheprovider tests/model/test_render.py "
   f"tests/train/test_loss.py tests/train/test_data.py tests/train/test_aux.py", pre)

from huggingface_hub import snapshot_download  # noqa: E402

backbone = snapshot_download(JOB["backbone"], local_dir="/kaggle/temp/backbone",
                             allow_patterns=["config.json", "*.bin", "*.safetensors"])
json.dump(JOB["cands"], open(f"{WORK}/cands.json", "w"), indent=1)
base = (f"cd {CODE} && {sys.executable} scripts/run_v2_candidates.py --data {data} --backbone {backbone} "
        f"--cands {WORK}/cands.json --device cuda")
sh(base + " --out /kaggle/temp/smoke --smoke", pre)
log("pre-flight passed (smoke candidate trained, exported, parity ok)")
sh(base + f" --out {WORK}/gen", f"{WORK}/train.log")
log("done")
