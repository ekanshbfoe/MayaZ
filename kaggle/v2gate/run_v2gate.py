"""Kaggle job (CPU only, no GPU quota): V2 Gate 1 + Gate 2 for MayaZ candidates (doc/rules/v2.md §4).

The stager writes JOB at the top of this file. Inputs: private dataset mayaz-v2-code (code/: src, server/app, scripts;
gate1/suites/*.jsonl) and candidate releases: either a release dataset (release/mayaz-17m/, the shipped M0) or the
output of a V2 training kernel (cands/<cid>/mayaz-17m/: served ONNX, tokenizer.json, temperatures.json).
Per candidate: (1) Gate 1 predictions through the shipped server path (scripts/v2diag_evaluate.py, ONNX Runtime CPU,
one thread per worker, preflight first); (2) Gate 2: JevBench public 231, setting C (one CPU thread), with VmHWM
sampled; (3) proxy dev set score (scripts/proxy_eval.py, Fable Q1). Outputs /kaggle/working/{gate1/<cid>/preds_*.jsonl,
jevbench/<cid>/mayaz-17m-C/, proxy/<cid>.json, job.log}; the ratchet (scripts/ratchet.py) runs on them afterwards.
JevBench lines carry "Self-run on JevBench public items, unofficial".
"""
import glob
import json
import os
import subprocess
import sys
import time

JOB = {}  # replaced by scripts/kaggle_stage_v2gate.py
T0 = time.time()
WORK = "/kaggle/working"
JB = "/kaggle/temp/jevbench"
LOG = open(f"{WORK}/job.log", "a")


def log(*a):
    line = f"[v2gate] [{time.time() - T0:7.0f}s] " + " ".join(map(str, a))
    print(line, flush=True)
    LOG.write(line + "\n")
    LOG.flush()


def sh(cmd, cwd=None, env=None):
    log("$", cmd)
    p = subprocess.Popen(cmd, shell=True, cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         text=True)
    for line in p.stdout:
        log("  ", line.rstrip())
    if p.wait():
        raise SystemExit(f"[v2gate] command failed ({p.returncode}): {cmd}")


def one(pattern):
    hits = sorted(glob.glob(pattern, recursive=True))
    if not hits:
        raise SystemExit(f"[v2gate] not found: {pattern}")
    return hits[0]


code = os.path.dirname(os.path.dirname(one("/kaggle/input/**/scripts/v2diag_evaluate.py")))
gate1 = os.path.dirname(os.path.dirname(one("/kaggle/input/**/gate1/suites/paws.jsonl")))
env = {**os.environ, "PYTHONPATH": f"{code}/src:{code}/server", "PYTHONDONTWRITEBYTECODE": "1",
       "OMP_NUM_THREADS": "1"}
log("job", JOB, "| code", code, "| gate1", gate1, "| cpus", os.cpu_count())
sh(f"{sys.executable} -m pip install -q " + " ".join(JOB["pip"]), env=env)

# candidate release roots: <root>/mayaz-17m/tokenizer.json
cands = {}
for cid, pattern in JOB["candidates"].items():
    tok = one(f"/kaggle/input/{pattern}/mayaz-17m/tokenizer.json")
    cands[cid] = os.path.dirname(os.path.dirname(tok))
log("candidates", cands)

if JOB.get("jevbench"):
    sh(f"git clone -q https://github.com/fstandhartinger/jevbench.git {JB}")
    sh(f"git -C {JB} checkout -q {JOB['jevbench_sha']}")
    sh(f"{sys.executable} -m pytest -q -p no:cacheprovider", cwd=JB, env=env)

for cid, rel in cands.items():
    sh(f"{sys.executable} {code}/scripts/v2diag_evaluate.py --items {gate1} --release {rel} --tiers mayaz-17m "
       f"--workers {JOB.get('workers', 4)} --limit {JOB.get('limit', 0)} --out {WORK}/gate1/{cid}", env=env)
    if JOB.get("jevbench"):
        sh(f"{sys.executable} {code}/scripts/jevbench_run.py --tier mayaz-17m --setting C --release {rel} "
           f"--jevbench {JB} --out-root {WORK}/jevbench/{cid}", env=env)
    # Fable Q1: proxy dev score per candidate (written as proxy/<cid>.json; selection = half A)
    os.makedirs(f"{WORK}/proxy_rel", exist_ok=True)
    if not os.path.exists(f"{WORK}/proxy_rel/{cid}"):
        os.symlink(f"{rel}/mayaz-17m", f"{WORK}/proxy_rel/{cid}")
    sh(f"{sys.executable} {code}/scripts/proxy_eval.py --proxy {code}/proxy --release {WORK}/proxy_rel/{cid} "
       f"--out {WORK}/proxy --threads 1 --max-temp 1000", env=env)
json.dump({"job": JOB, "candidates": cands, "seconds": round(time.time() - T0, 1)},
          open(f"{WORK}/v2gate_run.json", "w"), indent=1)
log("done")
