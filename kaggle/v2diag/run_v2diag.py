"""Kaggle job (CPU only): one stage of the V2 diagnostic suite. The stager writes JOB at the top of this file.

ingest (K0): scripts/v2diag_ingest.py -> /kaggle/working/k0 (diagnose/, sealed/, suites/, manifest, contamination)
eval (E1-E3): scripts/v2diag_evaluate.py on K0's diagnose + suites with the released tiers -> /kaggle/working/preds
aggregate (K5): scripts/v2diag_aggregate.py over K0 and every E output -> /kaggle/working/summary
Inputs: private datasets mayaz-v2diag-code (code/), mayaz-v1 (MayaZ data, K0 only), mayaz-jevbench-input (release/,
E only) and the outputs of earlier stages (kernel sources). No GPU is requested. Every log line carries LABEL.
"""
import glob
import os
import subprocess
import sys
import time

JOB = {}  # replaced by scripts/kaggle_stage_v2diag.py
LABEL = "Self-run diagnose half, unofficial"
T0 = time.time()
WORK = "/kaggle/working"
LOG = open(f"{WORK}/job.log", "a")


def log(*a):
    line = f"[{LABEL}] [{time.time() - T0:7.0f}s] " + " ".join(map(str, a))
    print(line, flush=True)
    LOG.write(line + "\n")
    LOG.flush()


def sh(cmd, env=None):
    log("$", cmd)
    p = subprocess.Popen(cmd, shell=True, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in p.stdout:
        log("  ", line.rstrip())
    if p.wait():
        raise SystemExit(f"[{LABEL}] command failed ({p.returncode}): {cmd}")


def one(pattern):
    hits = sorted(glob.glob(pattern, recursive=True))
    if not hits:
        raise SystemExit(f"[{LABEL}] not found: {pattern}")
    return hits[0]


# the code dataset's root (Kaggle flattens a single top-level folder, so match on scripts/ rather than code/)
code = os.path.dirname(os.path.dirname(one("/kaggle/input/**/scripts/v2diag_evaluate.py")))
env = {**os.environ, "PYTHONPATH": f"{code}/src:{code}/server", "PYTHONDONTWRITEBYTECODE": "1",
       "OMP_NUM_THREADS": "1"}
log("job", JOB, "| code", code, "| cpus", os.cpu_count())
sh(f"{sys.executable} -m pip install -q " + " ".join(JOB["pip"]), env=env)

if JOB["stage"] == "ingest":
    data = os.path.dirname(os.path.dirname(one("/kaggle/input/**/eval/typed_decisions.jsonl")))
    sh(f"{sys.executable} {code}/scripts/v2diag_ingest.py --data {data} --out {WORK}/k0", env=env)
elif JOB["stage"] == "eval":
    k0 = os.path.dirname(one("/kaggle/input/**/k0/manifest.json"))
    # the release root (the folder holding mayaz-17m/, mayaz-32m/, mayaz-68m/); the evaluator appends the tier
    rel = os.path.dirname(os.path.dirname(one("/kaggle/input/**/release/mayaz-17m/tokenizer.json")))
    for t in JOB["tiers"]:
        one(f"{rel}/{t}/tokenizer.json")
    # earlier parts of this shard (continuation kernels attach them as kernel sources); scoring stops at the budget
    done = sorted({os.path.dirname(p) for p in glob.glob("/kaggle/input/**/preds/preds_*.jsonl", recursive=True)})
    log("earlier parts", done, "| budget", JOB.get("budget_s", 0), "s")
    deadline = T0 + JOB["budget_s"] if JOB.get("budget_s") else 0
    sh(f"{sys.executable} {code}/scripts/v2diag_evaluate.py --items {k0} --release {rel} "
       f"--tiers {' '.join(JOB['tiers'])} --shard {JOB['shard']} --n-shards {JOB['n_shards']} "
       f"--workers {JOB['workers']} --limit {JOB.get('limit', 0)} --deadline {deadline} "
       f"--part {JOB.get('part', 0)} --done {' '.join(done)} --out {WORK}/preds", env=env)
elif JOB["stage"] == "aggregate":
    k0 = os.path.dirname(one("/kaggle/input/**/k0/manifest.json"))
    preds = sorted({os.path.dirname(p) for p in glob.glob("/kaggle/input/**/preds/run_*.json", recursive=True)})
    log("pred dirs", preds)
    sh(f"{sys.executable} {code}/scripts/v2diag_aggregate.py --items {k0} --preds {' '.join(preds)} "
       f"--out {WORK}/summary", env=env)
log("done")
