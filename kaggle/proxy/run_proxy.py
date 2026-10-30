"""Kaggle job (CPU only, no GPU quota): score V2 runs and the V1 trio on the proxy dev set (Phase 0.4 sweep).

The stager writes JOB at the top of this file. Inputs: private dataset mayaz-proxy-dev (code/src, code/scripts/
proxy_eval.py, proxy/proxy_dev_{A,B}.jsonl), the V2 training kernels' outputs (gen/cands/<cid>/mayaz-17m/) and
mayaz-jevbench-input (release/mayaz-{17m,32m,68m}/, the V1 served files). Each model gets a folder under
/kaggle/temp/models/<name>/ with symlinks (mayaz_fp32.onnx -> the served ONNX, tokenizer.json, render.json), and
JOB["workers"] processes run scripts/proxy_eval.py on disjoint model lists, one ONNX thread each. Outputs:
/kaggle/working/proxy_scores/<name>.json (as the local scorer writes them), missing.json, job.log.
"""
import glob
import json
import os
import subprocess
import sys
import time

JOB = {}  # replaced by scripts/kaggle_stage_proxy.py
T0 = time.time()
WORK = "/kaggle/working"
MODELS = "/kaggle/temp/models"
LOG = open(f"{WORK}/job.log", "a")


def log(*a):
    line = f"[proxy] [{time.time() - T0:7.0f}s] " + " ".join(map(str, a))
    print(line, flush=True)
    LOG.write(line + "\n")
    LOG.flush()


def one(pattern):
    hits = sorted(glob.glob(pattern, recursive=True))
    return hits[0] if hits else None


code = os.path.dirname(os.path.dirname(one("/kaggle/input/**/code/scripts/proxy_eval.py")))
PREFIX = JOB.get("prefix", "proxy_dev")  # proxy_dev_32: proxy-dev-32 (32M roadmap D1)
proxy = os.path.dirname(one(f"/kaggle/input/**/proxy/{PREFIX}_A.jsonl"))
env = {**os.environ, "PYTHONPATH": f"{code}/src", "PYTHONDONTWRITEBYTECODE": "1", "OMP_NUM_THREADS": "1"}
log("code", code, "| proxy", proxy, "| cpus", os.cpu_count(), "| models", len(JOB["models"]))
subprocess.run(f"{sys.executable} -m pip install -q " + " ".join(JOB["pip"]), shell=True, check=True, env=env)

ready, missing = [], []
for name, pat in JOB["models"].items():
    onnx = one(f"/kaggle/input/{pat}")
    if not onnx:
        missing.append(name)
        continue
    src = os.path.dirname(onnx)
    d = f"{MODELS}/{name}"
    os.makedirs(d, exist_ok=True)
    os.symlink(onnx, f"{d}/mayaz_fp32.onnx")
    for f in ("tokenizer.json", "render.json"):
        if os.path.exists(f"{src}/{f}"):
            os.symlink(f"{src}/{f}", f"{d}/{f}")
    ready.append(d)
json.dump(missing, open(f"{WORK}/missing.json", "w"))
log("ready", len(ready), "| missing", missing)

procs = []
for w in range(JOB["workers"]):
    part = ready[w::JOB["workers"]]
    if part:
        procs.append(subprocess.Popen(
            [sys.executable, f"{code}/scripts/proxy_eval.py", "--proxy", proxy, "--prefix", PREFIX,
             "--release", ",".join(part),
             "--out", f"{WORK}/proxy_scores", "--threads", "1", "--max-temp", "1000"],
            env=env, stdout=open(f"{WORK}/worker{w}.log", "w"), stderr=subprocess.STDOUT))
codes = [p.wait() for p in procs]
done = len(glob.glob(f"{WORK}/proxy_scores/*.json"))
log("workers exited", codes, "| scored", done, "of", len(ready))
if any(codes):
    raise SystemExit("[proxy] a worker failed; see worker*.log")
