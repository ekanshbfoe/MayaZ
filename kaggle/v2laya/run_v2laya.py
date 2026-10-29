"""Kaggle job: the V2-vs-Laya evaluation (engineer request 2026-10-29; doc/eval/V2_VS_LAYA.md). Evaluation only.

The stager (scripts/kaggle_stage_v2laya.py) writes JOB at the top of this file. Jobs:
  laya_gpu    Laya (laya==0.3.3, convaiinnovations/laya at a pinned revision) on T4 x2: one scripts/laya_predict.py
              process per GPU, each on its fixed id-hash shard (JOB["shards"]) of every evaluation set; with
              JOB["only_bare"], only the items with an option that has no description (the Fable VL-5 re-run).
  mayaz_cpu   one released MayaZ tier (JOB["release"], a g20 candidate from the gen kernel's output) on every CPU
              core: scripts/mayaz_predict_items.py, one single-threaded process per shard.
  laya_cpu    JevBench public-231 for Laya through JevBench's own laya_local adapter at its published setting (CPU,
              4 threads), then a 1-thread latency / peak-RSS sample of Laya on JOB["latency_n"] items.
  report      scripts/v2_vs_laya_report.py over every job's predictions (attached as kernel sources); only the
              aggregate report is written, so per-item predictions stay in these private kernels.
Evaluation sets: Gate 1 suites, proxy dev and yes/no dev (mayaz-v2-code), calib-dev (mayaz-v2-17m-data, the
temperature refit), V1/V2 calib-holdout (mayaz-v2-cpu-input/v1) and the diagnose halves (mayaz-v2diag-k0 output;
diagnose/ only, a sealed path raises in every reader). Every 5 min the main process logs each worker's last line.
"""
import glob
import json
import os
import subprocess
import sys
import time

JOB = {}  # replaced by scripts/kaggle_stage_v2laya.py
T0 = time.time()
WORK = os.environ.get("V2_WORK", "/kaggle/working")
INPUT = os.environ.get("V2_INPUT", "/kaggle/input")
TEMP = os.environ.get("V2_TEMP", "/kaggle/temp")
PY = sys.executable
CPUS = os.cpu_count() or 4


def log(*a):
    print(f"[v2laya {JOB.get('job')}] [{time.time() - T0:6.0f}s]", *a, flush=True)


def sh(cmd, env=None, check=True):
    log("$", cmd)
    rc = subprocess.run(cmd, shell=True, env=env).returncode
    if rc and check:
        raise SystemExit(f"command failed ({rc}): {cmd}")
    return rc


def one(pattern):
    hits = sorted(glob.glob(pattern, recursive=True))
    if not hits:
        raise SystemExit(f"[v2laya] not found: {pattern}")
    return hits[0]


def last_line(path):
    try:
        with open(path, "rb") as f:
            f.seek(max(0, os.path.getsize(path) - 4096))
            lines = [x for x in f.read().decode(errors="replace").splitlines() if x.strip()]
        return lines[-1][:300] if lines else ""
    except OSError:
        return ""


CODE = os.path.dirname(os.path.dirname(one(f"{INPUT}/**/scripts/laya_predict.py")))
env = {**os.environ, "PYTHONPATH": f"{CODE}/src:{CODE}/server:{CODE}", "PYTHONDONTWRITEBYTECODE": "1"}


def eval_sets():
    """name -> path list, the same for every model."""
    k0 = os.path.dirname(one(f"{INPUT}/**/diagnose/paws.jsonl"))
    return {"gate1": [f"{CODE}/gate1/suites"], "proxy": [f"{CODE}/proxy"], "yesno": [f"{CODE}/yesno"],
            "calib_dev": [one(f"{INPUT}/**/mayaz-v2-17m-data/**/calib_dev.jsonl")],
            "calib_holdout": [one(f"{INPUT}/**/v1/calib_holdout.jsonl")], "diagnose": [k0]}


def run_workers(cmds, logs, gpu=None):
    """Start one process per command, log a heartbeat every 5 min, fail if any worker fails."""
    procs = []
    for i, (cmd, lf) in enumerate(zip(cmds, logs, strict=True)):
        e = {**env, "CUDA_VISIBLE_DEVICES": str(i)} if gpu else {**env, "OMP_NUM_THREADS": "1"}
        log("start", cmd)
        procs.append(subprocess.Popen(cmd, shell=True, env=e, stdout=open(lf, "w"), stderr=subprocess.STDOUT))
    beat = time.time()
    while any(p.poll() is None for p in procs):
        time.sleep(15)
        if time.time() - beat >= JOB.get("heartbeat_s", 300):
            beat = time.time()
            for lf in logs:
                log("heartbeat", os.path.basename(lf), last_line(lf))
            if gpu:
                log("heartbeat gpu", subprocess.run("nvidia-smi --query-gpu=index,utilization.gpu,memory.used "
                                                    "--format=csv,noheader", shell=True, capture_output=True,
                                                    text=True).stdout.replace("\n", " | "))
    for lf, p in zip(logs, procs, strict=True):
        log("exit", p.returncode, os.path.basename(lf), last_line(lf))
    bad = [lf for lf, p in zip(logs, procs, strict=True) if p.returncode]
    if bad:
        for lf in bad:
            print(open(lf).read()[-3000:], flush=True)
        raise SystemExit(f"workers failed: {bad}")


def laya_snapshot():
    sh(f"{PY} -m pip install -q laya=={JOB['laya_version']}")
    from huggingface_hub import snapshot_download

    return snapshot_download("convaiinnovations/laya", revision=JOB["laya_revision"], local_dir=f"{TEMP}/laya",
                             allow_patterns=["*.json", "model.safetensors", "tokenizer/*", "encoder/*"],
                             ignore_patterns=["multilingual/*"])


def all_items():
    return " ".join(f"{n}={p}" for n, ps in eval_sets().items() for p in ps)


def job_laya_gpu():
    sh("nvidia-smi --query-gpu=name,memory.total --format=csv")
    model = laya_snapshot()
    os.makedirs(f"{WORK}/preds", exist_ok=True)
    cmds, logs = [], []
    for s in JOB["shards"]:
        tag = "laya_bare" if JOB.get("only_bare") else "laya"  # the Fable VL-5 re-run of bare-option items
        cmds.append(f"{PY} {CODE}/scripts/laya_predict.py --items {all_items()} --model {model} --device cuda "
                    f"--shard {s} --n-shards {JOB['n_shards']} --limit {JOB.get('limit', 0)} "
                    f"{'--only-bare ' if JOB.get('only_bare') else ''}--out {WORK}/preds/{tag}_s{s}.jsonl")
        logs.append(f"{WORK}/{tag}_s{s}.log")
    run_workers(cmds, logs, gpu=True)


def job_mayaz_cpu():
    rel = one(f"{INPUT}/**/gen/cands/{JOB['release']}/mayaz-17m/mayaz_fp32.onnx").rsplit("/", 1)[0]
    sh(f"{PY} -m pip install -q " + " ".join(JOB.get("pip", [])))
    os.makedirs(f"{WORK}/preds", exist_ok=True)
    n = JOB.get("workers") or CPUS
    cmds = [f"{PY} {CODE}/scripts/mayaz_predict_items.py --items {all_items()} --release {rel} --shard {s} "
            f"--n-shards {n} --limit {JOB.get('limit', 0)} --out {WORK}/preds/{JOB['release']}_s{s}.jsonl"
            for s in range(n)]
    run_workers(cmds, [f"{WORK}/{JOB['release']}_s{s}.log" for s in range(n)])


def job_laya_cpu():
    model = laya_snapshot()
    jb = f"{TEMP}/jevbench"
    sh(f"git clone -q https://github.com/fstandhartinger/jevbench.git {jb} && git -C {jb} checkout -q "
       f"{JOB['jevbench_sha']}")
    out = f"{WORK}/jevbench_laya"
    os.makedirs(out, exist_ok=True)
    tasks = ",".join(f"datasets/public/{f}.jsonl" for f in ("original", "easy", "hard"))
    sh(f"cd {jb} && {PY} -m jevbench.cli run --tasks {tasks} --adapter laya_local --endpoint {model} "
       f"--model convaiinnovations/laya --revision {JOB['laya_revision']} --results {out}/results.jsonl "
       f"--ledger {out}/ledger.jsonl --raw-dir {out}/raw --cost-basis local_cpu_no_provider_tariff "
       f"--reserve-usd 0 --cap-usd 0 --limit {JOB.get('limit') or 231} > {out}/run.log 2>&1", check=False)
    log("jevbench", last_line(f"{out}/run.log"))
    sh(f"tar czf {out}/raw.tgz -C {out} raw && rm -rf {out}/raw", check=False)
    # 1-thread latency and peak RSS on a fixed sample (MayaZ's served setting is one ONNX thread)
    lat = f"{WORK}/latency"
    os.makedirs(lat, exist_ok=True)
    cmd = (f"{PY} {CODE}/scripts/laya_predict.py --items {eval_sets()['calib_holdout'][0]} --model {model} "
           f"--device cpu --threads 1 --shard 0 --n-shards {JOB['latency_shards']} --out {lat}/laya_cpu1.jsonl")
    p = subprocess.Popen(cmd, shell=True, env={**env, "OMP_NUM_THREADS": "1"}, start_new_session=True)
    hwm = 0.0
    while p.poll() is None:
        for pid in subprocess.run(f"pgrep -g {p.pid}", shell=True, capture_output=True, text=True).stdout.split():
            try:
                for line in open(f"/proc/{pid}/status"):
                    if line.startswith("VmHWM"):
                        hwm = max(hwm, int(line.split()[1]) / 1024)
            except OSError:
                pass
        time.sleep(1)
    json.dump({"vmhwm_mb": round(hwm, 1), "threads": 1, "rc": p.returncode}, open(f"{lat}/memory.json", "w"))
    log("latency sample done, VmHWM", round(hwm, 1), "MB")


def job_report():
    sh(f"{PY} -m pip install -q " + " ".join(JOB.get("pip", [])))  # mayaz.runtime imports onnxruntime
    sets = eval_sets()
    preds = {}
    for m, pat in JOB["models"].items():  # a model's shards may sit in several kernels' outputs
        dirs = sorted({os.path.dirname(f) for f in glob.glob(f"{INPUT}/**/preds/{pat}", recursive=True)})
        if not dirs:
            raise SystemExit(f"[v2laya] no predictions for {m} ({pat})")
        preds[m] = ",".join(dirs)
    over = {}
    for m, pat in JOB.get("overrides", {}).items():  # rows that replace a model's earlier rows (Fable VL-5)
        dirs = sorted({os.path.dirname(f) for f in glob.glob(f"{INPUT}/**/preds/{pat}", recursive=True)})
        if not dirs:
            raise SystemExit(f"[v2laya] no override predictions for {m} ({pat})")
        over[m] = ",".join(dirs)
    k0 = sets["diagnose"][0]
    args = [f"--model {m}={d}" for m, d in preds.items()] + [f"--override {m}={d}" for m, d in over.items()]
    args += [f"--set diagnose/{os.path.basename(f)[:-6]}:neutral={f}" for f in sorted(glob.glob(f"{k0}/*.jsonl"))]
    args += [f"--set calib_holdout:home_turf={sets['calib_holdout'][0]}", f"--set yesno:home_turf={sets['yesno'][0]}",
             f"--set proxy:home_turf={sets['proxy'][0]}"]
    sh(f"{PY} {CODE}/scripts/v2_vs_laya_report.py {' '.join(args)} --ref laya --gate1 {sets['gate1'][0]} "
       f"--proxy {sets['proxy'][0]} --calib-dev {sets['calib_dev'][0]} --out {WORK}/report", env)


log("job", JOB, "| code", CODE, "| cpus", CPUS)
{"laya_gpu": job_laya_gpu, "mayaz_cpu": job_mayaz_cpu, "laya_cpu": job_laya_cpu, "report": job_report}[JOB["job"]]()
log("done")
