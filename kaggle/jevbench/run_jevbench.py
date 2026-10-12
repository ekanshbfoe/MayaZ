"""Kaggle job (testing phase 1): self-run JevBench public items against the three MayaZ tiers, unofficial.

Inputs (private datasets): mayaz-jevbench-input (code/: src/mayaz, server/app, scripts; release/mayaz-*/: served
ONNX + tokenizer + temperatures; job.json with the pinned JevBench commit) and mayaz-v1 (for the contamination
check). Steps: pin the server requirements (onnxruntime-gpu = the export's onnxruntime version), clone JevBench at
the pinned commit and run its offline tests, then for each tier and setting (C = one CPU thread, G = T4 GPU) start
the MayaZ server and drive it with JevBench's own CLI (`--adapter typesafe`, POST /v1/systemone). Finally
scripts/jevbench_report.py writes the aggregates. Outputs: /kaggle/working/{jevbench/, report/, job.log}.
Every log line is labelled with LABEL.
"""
import glob
import json
import os
import subprocess
import sys
import time

LABEL = "Self-run on JevBench public items, unofficial"
T0 = time.time()
WORK = "/kaggle/working"
JB = "/kaggle/temp/jevbench"
LOG = open(f"{WORK}/job.log", "a")


def log(*a):
    line = f"[{LABEL}] [{time.time() - T0:7.0f}s] " + " ".join(map(str, a))
    print(line, flush=True)
    LOG.write(line + "\n")
    LOG.flush()


def sh(cmd, cwd=None, env=None):
    log("$", cmd)
    p = subprocess.run(cmd, shell=True, cwd=cwd, env=env, capture_output=True, text=True)
    for line in (p.stdout + p.stderr).splitlines()[-40:]:
        log("  ", line)
    if p.returncode:
        raise SystemExit(f"[{LABEL}] command failed ({p.returncode}): {cmd}")
    return p.stdout


inp = os.path.dirname(glob.glob("/kaggle/input/**/job.json", recursive=True)[0])
job = json.load(open(f"{inp}/job.json"))
data = os.path.dirname(glob.glob("/kaggle/input/**/eval/typed_decisions.jsonl", recursive=True)[0])
data = os.path.dirname(data)
code = f"{inp}/code"
log("job", job, "| input", inp, "| mayaz data", data)

sh("nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv")
sh(f"{sys.executable} -m pip uninstall -y -q onnxruntime || true")  # the CPU wheel would shadow onnxruntime-gpu
sh(f"{sys.executable} -m pip install -q " + " ".join(job["pip"]))
# onnxruntime-gpu needs the CUDA / cuDNN libraries that ship as pip wheels on Kaggle (nvidia-*-cu12)
libs = sorted(glob.glob(os.path.join(os.path.dirname(os.__file__), "site-packages", "nvidia", "*", "lib"))
              + glob.glob("/usr/local/lib/python3*/dist-packages/nvidia/*/lib"))
env = {**os.environ, "PYTHONPATH": f"{code}/src", "PYTHONDONTWRITEBYTECODE": "1",
       "LD_LIBRARY_PATH": ":".join([*libs, os.environ.get("LD_LIBRARY_PATH", "")])}
sh(f"{sys.executable} -c \"import onnxruntime as o; print(o.__version__, o.get_available_providers())\"", env=env)

sh(f"git clone -q https://github.com/fstandhartinger/jevbench.git {JB}")
sh(f"git -C {JB} checkout -q {job['jevbench_sha']}")
sh(f"git -C {JB} rev-parse HEAD")
sh(f"{sys.executable} -m pytest -q -p no:cacheprovider", cwd=JB, env=env)

for tier in job["tiers"]:
    for setting in job["settings"]:
        sh(f"{sys.executable} {code}/scripts/jevbench_run.py --tier {tier} --setting {setting} "
           f"--release {inp}/release --jevbench {JB} --out-root {WORK}/jevbench", env=env)

sh(f"{sys.executable} {code}/scripts/jevbench_report.py --jevbench {JB} --runs {WORK}/jevbench --data {data} "
   f"--out {WORK}/report", env=env)
log("done")
