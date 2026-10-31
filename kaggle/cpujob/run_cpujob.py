"""Kaggle job (CPU only, no GPU quota): the data builds and scans the local machine must not run (engineer rule
2026-10-19: no heavy CPU work locally). The stager (scripts/kaggle_stage_cpujob.py) writes JOB at the top of this file.

Inputs: mayaz-v2-code (code/: src, scripts, gate1/suites, proxy/), mayaz-v2-17m-data (calib_dev, the current train
file), mayaz-v1 (V1 train/calib/test/eval, protected keys only), mayaz-v2-cpu-input (train_h3, BoolQ raw), and the
training kernels named in kernel_sources (their gen/cands/<cid>/mayaz-17m/ releases). The repo layout is rebuilt under
/kaggle/temp/mayaz (data/ as symlinks), so the scripts run with their usual paths. Steps (JOB["steps"]) run in order;
a step may list "parallel" sub-steps. Outputs: whatever the steps write under /kaggle/working, plus job.log and
timeline.json.
"""
import glob
import json
import os
import shutil
import subprocess
import sys
import time

JOB = {}  # replaced by scripts/kaggle_stage_cpujob.py
T0 = time.time()
WORK, INPUT, TEMP = "/kaggle/working", "/kaggle/input", "/kaggle/temp"
CODE, JB, MODELS = f"{TEMP}/mayaz", f"{TEMP}/jevbench", f"{TEMP}/models"
PY = sys.executable
TIMELINE = []
LOG = open(f"{WORK}/job.log", "a")


def log(*a):
    line = f"[cpujob] [{time.time() - T0:7.0f}s] " + " ".join(map(str, a))
    print(line, flush=True)
    LOG.write(line + "\n")
    LOG.flush()


def one(pattern):
    hits = sorted(glob.glob(pattern, recursive=True))
    if not hits:
        tree = sorted(glob.glob(f"{INPUT}/**/*", recursive=True))
        log("input tree:", len(tree), "paths;", *[t for t in tree if t.count("/") <= 7][:80])
        raise SystemExit(f"[cpujob] input not found: {pattern}")
    return hits[0]


def link(src, dst):
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    if not os.path.lexists(dst):
        os.symlink(src, dst)


def setup():
    code_src = os.path.dirname(os.path.dirname(one(f"{INPUT}/**/scripts/build_yesno_dev.py")))  # as run_v2gen
    shutil.copytree(code_src, CODE, symlinks=True)
    # V1: the mayaz-v1 dataset (train, calib, test, eval/) plus the later calib-dev / calib-holdout split, which only
    # mayaz-v2-cpu-input carries (v1/); holdout is read for exact keys only
    v1 = os.path.dirname(os.path.dirname(one(f"{INPUT}/**/eval/boolq.jsonl")))
    for f in [*glob.glob(f"{v1}/*.jsonl"), *glob.glob(f"{INPUT}/**/v1/*.jsonl", recursive=True)]:
        link(f, f"{CODE}/data/mayaz_v1/{os.path.basename(f)}")
    link(f"{v1}/eval", f"{CODE}/data/mayaz_v1/eval")
    for f in JOB["v2_files"]:
        link(one(f"{INPUT}/**/{f}"), f"{CODE}/data/mayaz_v2_17m/{f}")
    for f in JOB.get("raw_files", []):
        link(one(f"{INPUT}/**/raw/{f}"), f"{CODE}/data/raw/{f}")
    link(f"{CODE}/gate1/suites", f"{CODE}/data/gate1/suites")
    link(f"{CODE}/proxy", f"{CODE}/data/proxy_dev")
    for dst, pat in JOB.get("links", {}).items():  # files from JOB["datasets"], e.g. proxy-dev-32 halves
        link(one(f"{INPUT}/{pat}"), f"{CODE}/{dst}")
    if os.path.isdir(f"{CODE}/yesno"):
        link(f"{CODE}/yesno", f"{CODE}/data/yesno_dev")
    subprocess.run(f"git clone -q https://github.com/fstandhartinger/jevbench.git {JB} && "
                   f"git -C {JB} checkout -q {JOB['jevbench_sha']}", shell=True, check=True)
    if JOB.get("gpu"):  # the CPU wheel would shadow onnxruntime-gpu (as kaggle/jevbench/run_jevbench.py)
        subprocess.run(f"{PY} -m pip uninstall -y -q onnxruntime || true", shell=True, check=True)
    subprocess.run(f"{PY} -m pip install -q " + " ".join(JOB["pip"]), shell=True, check=True)
    for name, pat in JOB.get("models", {}).items():
        onnx = one(f"{INPUT}/{pat}")
        d = f"{MODELS}/{name}/{JOB.get('tier', 'mayaz-17m')}"
        os.makedirs(d, exist_ok=True)
        for f in ("mayaz_fp32.onnx", "tokenizer.json", "render.json", "temperatures.json"):
            if os.path.exists(f"{os.path.dirname(onnx)}/{f}"):
                link(f"{os.path.dirname(onnx)}/{f}", f"{d}/{f}")
    log("setup done | cpus", os.cpu_count(), "| models", len(JOB.get("models", {})))


def expand(cmd):
    return cmd.format(PY=PY, CODE=CODE, JB=JB, WORK=WORK, MODELS=MODELS)


def run(steps):
    env = {**os.environ, "PYTHONPATH": f"{CODE}/src", "PYTHONDONTWRITEBYTECODE": "1", "OMP_NUM_THREADS": "1"}
    if JOB.get("gpu"):  # onnxruntime-gpu loads CUDA / cuDNN from Kaggle's nvidia-*-cu12 pip wheels
        libs = sorted(glob.glob(f"{os.path.dirname(os.__file__)}/site-packages/nvidia/*/lib")
                      + glob.glob("/usr/local/lib/python3*/dist-packages/nvidia/*/lib"))
        env["LD_LIBRARY_PATH"] = ":".join([*libs, os.environ.get("LD_LIBRARY_PATH", "")])
        subprocess.run("nvidia-smi --query-gpu=name,memory.total --format=csv", shell=True)
        subprocess.run(f"{PY} -c \"import onnxruntime as o; print(o.__version__, o.get_available_providers())\"",
                       shell=True, env=env)
    for st in steps:
        cmds = st["parallel"] if "parallel" in st else [st]
        t = time.time()
        procs = []
        for c in cmds:
            log("$", c["name"], expand(c["cmd"]))
            procs.append((c, subprocess.Popen(expand(c["cmd"]), shell=True, cwd=CODE, env=env,
                                              stdout=open(f"{WORK}/{c['name']}.log", "w"),
                                              stderr=subprocess.STDOUT)))
        for c, p in procs:
            rc = p.wait()
            TIMELINE.append({"step": c["name"], "rc": rc, "s": round(time.time() - t, 1)})
            log(c["name"], "exit", rc, f"{time.time() - t:.0f}s")
            print(open(f"{WORK}/{c['name']}.log").read()[-3000:], flush=True)
        json.dump(TIMELINE, open(f"{WORK}/timeline.json", "w"), indent=1)
        if any(x["rc"] for x in TIMELINE):
            raise SystemExit("[cpujob] a step failed; see its log")


setup()
run(JOB["steps"])
log("done")
