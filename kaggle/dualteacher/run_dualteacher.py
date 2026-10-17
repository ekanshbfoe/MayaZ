"""Kaggle job, Phase 1b dual teacher (rev. 3 roadmap): both T4s busy from start to finish.

Inputs (attached private dataset mayaz-dualteacher-input): job.json, items.jsonl, agree_{paws,boolq}.jsonl,
exclusion_keys.txt and code/ (dt_lib, rows, prompts, calibrate, prep_deberta, deberta_crossfit, qwen_score).
t = 0: two CPU preps in parallel - prep_deberta (pool, DeBERTa download, one tokenisation) and prep_qwen (uv venv with
the pinned vLLM, Qwen AWQ download). One shared queue [qwen (pinned to GPU 1), fold0..fold4]: GPU 0 starts folds as
soon as its prep is done, GPU 1 runs Qwen then takes the remaining folds (dt_lib.Scheduler; a failed job is retried
once in the fp32 fallback). Outputs (/kaggle/working, a few MB): deberta_oof_*.jsonl, deberta_agree_*.jsonl,
fold_*.json, train_ids_*.txt, qwen_raw.jsonl, qwen.json, pool_manifest.json, gpu_trace.csv, logs/, summary.json.
Model weights and the venv live under /tmp, never in the output. Exit 1 if any job failed.
"""
import glob
import json
import os
import subprocess
import sys
import threading
import time

T0 = time.time()
WORK = "/kaggle/working"
BUDGET_S = 11 * 3600


def log(*a):
    print(f"[{time.time() - T0:7.0f}s]", *a, flush=True)


INP = os.path.dirname(glob.glob("/kaggle/input/**/exclusion_keys.txt", recursive=True)[0])
CODE = os.path.join(INP, "code")
sys.path.insert(0, CODE)
import dt_lib  # noqa: E402

job = json.load(open(os.path.join(INP, "job.json")))
os.makedirs(f"{WORK}/logs", exist_ok=True)
gpus = subprocess.run("nvidia-smi -L", shell=True, capture_output=True, text=True).stdout.strip().splitlines()
log("GPUs:", gpus)
if len(gpus) != 2:
    log(f"expected 2 GPUs, found {len(gpus)}: stopping before any work")
    sys.exit(2)
DEADLINE = T0 + BUDGET_S


def run_logged(name, cmd, env=None):
    with open(f"{WORK}/logs/{name}.log", "w") as f:
        p = subprocess.run(cmd, shell=True, stdout=f, stderr=subprocess.STDOUT, env={**os.environ, **(env or {})})
    tail = open(f"{WORK}/logs/{name}.log").read().strip().splitlines()[-3:]
    log(f"{name}: exit {p.returncode}", *(f"\n    {x[:300]}" for x in tail))
    return p.returncode


prep = {"deberta": threading.Event(), "qwen": threading.Event()}
prep_rc = {}


def prep_deberta():
    prep_rc["deberta"] = run_logged("prep_deberta", f"python {CODE}/prep_deberta.py --input {INP} --work {WORK}")
    prep["deberta"].set()


def prep_qwen():
    q = job["qwen"]
    cmd = (f"pip install -q uv && uv venv -q -p {q['python']} /tmp/vllm && "
           f"uv pip install -q -p /tmp/vllm/bin/python vllm=={q['vllm']} {' '.join(q.get('extra', []))} && "
           f"/tmp/vllm/bin/python -c \"from huggingface_hub import snapshot_download; "
           f"snapshot_download('{job['qwen_model']['repo']}', revision='{job['qwen_model']['revision']}', "
           f"local_dir='{job['qwen_dir']}')\" && df -h /tmp | tail -1")
    prep_rc["qwen"] = run_logged("prep_qwen", cmd)
    prep["qwen"].set()


def ready(which):
    return prep[which].is_set


def run_qwen(gpu, attempt):
    if prep_rc.get("qwen"):
        return "prep_failed"
    return run_logged(f"qwen.a{attempt}", f"/tmp/vllm/bin/python {CODE}/qwen_score.py --input {INP} --work {WORK}",
                      {"CUDA_VISIBLE_DEVICES": str(gpu), "VLLM_WORKER_MULTIPROC_METHOD": "spawn"})


def run_fold(k):
    def run(gpu, attempt):
        if prep_rc.get("deberta"):
            return "prep_failed"
        return run_logged(f"fold{k}.a{attempt}",
                          f"python {CODE}/deberta_crossfit.py --work {WORK} --job {INP}/job.json --fold {k} "
                          f"--attempt {attempt} --deadline {DEADLINE}",
                          {"CUDA_VISIBLE_DEVICES": str(gpu), "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"})
    return run


stop_trace = threading.Event()
SMI_QUERY = "nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader,nounits"


def trace():
    with open(f"{WORK}/gpu_trace.csv", "w") as f:
        f.write("t,gpu,util,mem_mib\n")
        while not stop_trace.wait(30):
            out = subprocess.run(SMI_QUERY, shell=True, capture_output=True, text=True).stdout
            for line in out.strip().splitlines():
                f.write(f"{time.time() - T0:.0f},{line.replace(' ', '')}\n")
            f.flush()


threading.Thread(target=trace, daemon=True).start()
threading.Thread(target=prep_deberta, daemon=True).start()
if job.get("run_qwen", True):
    threading.Thread(target=prep_qwen, daemon=True).start()
jobs = []
if job.get("run_qwen", True):
    jobs.append(dt_lib.Job("qwen", run_qwen, gpu=1, ready=ready("qwen")))
jobs += [dt_lib.Job(f"fold{k}", run_fold(k), ready=ready("deberta")) for k in job["folds"]]
done = dt_lib.Scheduler(jobs, [0, 1], stop=lambda: time.time() > DEADLINE - 600).run()
stop_trace.set()


def load(p):
    return json.load(open(p)) if os.path.exists(p) else None


util = {}
for line in open(f"{WORK}/gpu_trace.csv").read().splitlines()[1:]:
    _, g, u, m = line.split(",")
    d = util.setdefault(g, {"samples": 0, "busy": 0, "peak_mem_mib": 0})
    d["samples"] += 1
    d["busy"] += int(u) > 10
    d["peak_mem_mib"] = max(d["peak_mem_mib"], int(m))
summary = {"gpus": gpus, "status": done, "wall_s": round(time.time() - T0), "prep_rc": prep_rc,
           "jobs": {j.name: j.log for j in jobs}, "pool": load(f"{WORK}/pool_manifest.json"),
           "folds": {k: load(f"{WORK}/fold_{k}.json") for k in job["folds"]}, "qwen": load(f"{WORK}/qwen.json"),
           "gpu_busy_share": {g: round(d["busy"] / max(1, d["samples"]), 3) for g, d in util.items()},
           "gpu_peak_mem_mib": {g: d["peak_mem_mib"] for g, d in util.items()}, "smoke": bool(job.get("smoke"))}
json.dump(summary, open(f"{WORK}/summary.json", "w"), indent=1)
log(json.dumps({k: summary[k] for k in ("status", "wall_s", "gpu_busy_share", "gpu_peak_mem_mib")}))
sys.exit(0 if set(done.values()) == {"ok"} else 1)
