"""Kaggle job (GPU): one V2 generation in one kernel: Step-0 training on every GPU at once, then Gate 1, Gate 2
(JevBench) and the ratchet for each candidate as soon as it is trained (doc/rules/v2.md §3-5).

The stager (scripts/kaggle_stage_v2gen.py) writes JOB at the top of this file. Inputs: private datasets mayaz-v2-code
(code/: src, server/app, scripts, tests; gate1/suites; best/: M_{N-1} Gate 1 predictions, JevBench run, noise floor)
and mayaz-v2-17m-data. Speed comes only from scheduling; the evaluation is unchanged:
  - one trainer process per GPU (CUDA_VISIBLE_DEVICES), candidates dealt round-robin, Step 0 each (fresh backbone);
  - while the GPUs train, finished candidates go through the same immutable evaluators as the separate gate kernel
    (scripts/v2diag_evaluate.py on ONNX Runtime CPU, scripts/jevbench_run.py setting C, scripts/ratchet.py against
    best/ with the noise floor), on the CPU cores the trainers leave free.
Pre-flight as in run_v2train.py (GPU, renderer/loss/aux tests, 30-step smoke candidate). GPU utilisation is sampled
every 30 s into gpu_util.csv to size the next generation.
Outputs (/kaggle/working): gen/cands/<cid>/..., gen/generation.json, gate1/<cid>/, jevbench/<cid>/, proxy/<cid>.json
(proxy dev score, Fable Q1), ratchet/<cid>.json, timeline.json, logs. The local judge
(scripts/v2_judge_generation.py --ratchet-dir) reuses ratchet/ when its "against" id matches research/v2-17m/best.json.
"""
import glob
import json
import os
import shutil
import subprocess
import sys
import time

JOB = {}  # replaced by scripts/kaggle_stage_v2gen.py
T0 = time.time()
WORK = os.environ.get("V2_WORK", "/kaggle/working")
INPUT = os.environ.get("V2_INPUT", "/kaggle/input")
TEMP = os.environ.get("V2_TEMP", "/kaggle/temp")
CODE = f"{TEMP}/mayaz"
JB = f"{TEMP}/jevbench"
PY = sys.executable
CPUS = os.cpu_count() or 4
TIMELINE = []


def log(*a):
    print(f"[v2gen] [{time.time() - T0:7.0f}s]", *a, flush=True)


def mark(event, **kw):
    TIMELINE.append({"t": round(time.time() - T0, 1), "event": event, **kw})


def sh(cmd, logfile, env=None, check=True):
    log("$", cmd)
    with open(logfile, "a") as f:
        p = subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env)
        for line in p.stdout:
            print(line, end="", flush=True)
            f.write(line)
        p.wait()
    if p.returncode and check:
        raise SystemExit(f"command failed ({p.returncode}): {cmd}")
    return p.returncode


def one(pattern):
    hits = sorted(glob.glob(pattern, recursive=True))
    if not hits:
        raise SystemExit(f"[v2gen] not found: {pattern}")
    return hits[0]


src = os.path.dirname(os.path.dirname(one(f"{INPUT}/**/scripts/run_v2_candidates.py")))
shutil.copytree(src, CODE, dirs_exist_ok=True)
# the tier's proxy dev set (Fable G32-1 G1): 17M the code package's proxy/, 32M proxy-dev-32 from its own dataset
PROXY_DIR = os.path.dirname(one(f"{INPUT}/{JOB['proxy']['glob']}")) if JOB.get("proxy") else f"{CODE}/proxy"
PROXY_PREFIX = JOB.get("proxy", {}).get("prefix", "proxy_dev")
data = os.path.dirname(one(f"{INPUT}/**/{JOB.get('data_marker', 'v2_17m_report.json')}"))
TIER = JOB.get("tier", "mayaz-17m")  # 32M roadmap: the release folder / evaluator tier of this generation
gate1 = f"{CODE}/gate1"
best = f"{CODE}/best"
env = {**os.environ, "PYTHONPATH": f"{CODE}/src:{CODE}/server:{CODE}", "PYTHONDONTWRITEBYTECODE": "1",
       "MAYAZ_TIER": TIER, "MAYAZ_EXPORT_CHUNK": JOB.get("export_chunk", ""),
       # the JevBench path serves at the length every baseline anchor was measured at (512 positions, before the
       # 1,536 default of f3fbd87 and the dynamic cap), so Gate 2 and the RSS reading compare like with like
       "MAYAZ_MEMCAP": "off", "MAYAZ_MAX_POSITIONS": str(JOB.get("serve_max_positions", 512))}
genv = {**env, "OMP_NUM_THREADS": "1"}  # evaluators: one ONNX Runtime thread per worker, as in the gate kernel
os.makedirs(WORK, exist_ok=True)
pre = f"{WORK}/preflight.log"
log("job", JOB, "| code", src, "| data", data, "| cpus", CPUS)
if JOB.get("device", "cuda") == "cuda":
    sh("nvidia-smi --query-gpu=name,memory.total --format=csv", pre)
    n_gpu = len(subprocess.run("nvidia-smi -L", shell=True, capture_output=True, text=True).stdout.splitlines())
else:
    n_gpu = 0
n_workers = max(1, min(n_gpu or 1, JOB.get("max_workers", 8), len(JOB["cands"])))
if JOB.get("pip"):
    sh(f"{PY} -m pip install -q " + " ".join(JOB["pip"]), pre)
if JOB.get("tests", True):
    sh(f"cd {CODE} && {PY} -m pytest -q -p no:cacheprovider -m gpu tests/model tests/train", pre, env)
    sh(f"cd {CODE} && {PY} -m pytest -q -p no:cacheprovider tests/model/test_render.py "
       f"tests/train/test_loss.py tests/train/test_data.py tests/train/test_aux.py", pre, env)
if JOB["backbone"] == "tiny":
    backbone = "tiny"
else:
    from huggingface_hub import snapshot_download

    backbone = snapshot_download(JOB["backbone"], revision=JOB.get("backbone_revision"), local_dir=f"{TEMP}/backbone",
                                 allow_patterns=["config.json", "*.bin", "*.safetensors"])
if JOB.get("jevbench"):
    sh(f"git clone -q https://github.com/fstandhartinger/jevbench.git {JB}", pre)
    sh(f"git -C {JB} checkout -q {JOB['jevbench_sha']}", pre)
    sh(f"cd {JB} && {PY} -m pytest -q -p no:cacheprovider", pre, genv)
dev = JOB.get("device", "cuda")
base = f"cd {CODE} && {PY} scripts/run_v2_candidates.py --data {data} --backbone {backbone} --device {dev}"
json.dump(JOB["cands"], open(f"{WORK}/cands.json", "w"), indent=1)
if JOB.get("smoke", True):
    sh(base + f" --cands {WORK}/cands.json --out {TEMP}/smoke --smoke", pre, env)
mark("preflight_done", gpus=n_gpu, workers=n_workers)
log(f"pre-flight passed; {len(JOB['cands'])} candidates on {n_workers} trainer(s)")

# --- training: one process per GPU, candidates dealt round-robin ---
util = None
if n_gpu:
    util = subprocess.Popen(f"nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used --format=csv -l 30 "
                            f"> {WORK}/gpu_util.csv", shell=True)
trainers = []
for w in range(n_workers):
    q = JOB["cands"][w::n_workers]
    json.dump(q, open(f"{WORK}/cands_w{w}.json", "w"), indent=1)
    wenv = {**env, "CUDA_VISIBLE_DEVICES": str(w)} if n_gpu else env
    lf = open(f"{WORK}/train_w{w}.log", "w")
    p = subprocess.Popen(base + f" --cands {WORK}/cands_w{w}.json --out {WORK}/gen --gen-file generation_w{w}.json",
                         shell=True, stdout=lf, stderr=subprocess.STDOUT, env=wenv, start_new_session=True)
    trainers.append((p, lf, [c["cid"] for c in q]))
    mark("trainer_start", worker=w, cids=[c["cid"] for c in q])


def gate(cid, cand, workers):
    rel = f"{WORK}/gen/cands/{cid}"
    lf = f"{WORK}/gate_{cid}.log"
    t = time.time()
    to = f"timeout {JOB.get('eval_timeout_s', 1800)}"  # a hung evaluator must not hold the GPU session open
    rc = sh(f"{to} {PY} {CODE}/scripts/v2diag_evaluate.py --items {gate1} --release {rel} --tiers {TIER} "
            f"--workers {workers} --limit {JOB.get('limit', 0)} --out {WORK}/gate1/{cid}", lf, genv, check=False)
    if JOB.get("jevbench") and not rc:
        rc = sh(f"{to} {PY} {CODE}/scripts/jevbench_run.py --tier {TIER} --setting C --release {rel} "
                f"--jevbench {JB} --out-root {WORK}/jevbench/{cid}", lf, genv, check=False)
        # thousands of per-item raw files make the output download slow; one archive per candidate instead
        for raw in glob.glob(f"{WORK}/jevbench/{cid}/*/raw"):
            sh(f"tar czf {raw}.tgz -C {os.path.dirname(raw)} raw && rm -rf {raw}", lf, check=False)
    if not rc:  # Fable Q1: proxy dev score (selection = half A); the judge refuses to promote a recipe without it
        sh(f"{to} {PY} {CODE}/scripts/proxy_eval.py --proxy {PROXY_DIR} --prefix {PROXY_PREFIX} "
           f"--release {rel}/{TIER} --out {WORK}/proxy --threads 1 --max-temp 1000", lf, genv, check=False)
        if os.path.exists(f"{CODE}/yesno/yesno_dev_A.jsonl"):  # the yes/no dev set (contrast metric from Gen C)
            sh(f"{to} {PY} {CODE}/scripts/proxy_eval.py --proxy {CODE}/yesno --prefix yesno_dev "
               f"--release {rel}/{TIER} --out {WORK}/yesno --threads 1 --max-temp 1000", lf, genv, check=False)
    preds = f"{WORK}/gate1/{cid}/preds_{TIER}_s0.jsonl"
    if not rc and cand.get("targets") and not JOB.get("by_recipe") and os.path.exists(f"{best}/gate1_preds.jsonl"):
        os.makedirs(f"{WORK}/ratchet", exist_ok=True)
        cmd = (f"cd {CODE} && {to} {PY} scripts/ratchet.py --id {cid} --target {','.join(cand['targets'])} "
               f"--gate1 {gate1} --a-gate1 {best}/gate1_preds.jsonl --b-gate1 {preds} "
               f"--noise-floor {best}/noise_floor.json --out {WORK}/ratchet/{cid}.json")
        if JOB.get("jevbench"):
            cmd += f" --a-jev {best}/jev --b-jev {WORK}/jevbench/{cid}/{TIER}-C"
        sh(cmd, lf, env, check=False)  # exit 1/2 = FAIL/PENDING verdicts, not errors
        r = f"{WORK}/ratchet/{cid}.json"
        if os.path.exists(r):
            d = json.load(open(r))
            d["against"] = JOB.get("best_id")
            json.dump(d, open(r, "w"), indent=1, default=float)
    mark("gated", cid=cid, rc=rc, seconds=round(time.time() - t, 1), workers=workers)


cands = {c["cid"]: c for c in JOB["cands"]}
done = set()
bad_reads = {}
deadline = T0 + JOB.get("deadline_s", 4 * 3600)  # watchdog: a hung trainer must not run to Kaggle's 12 h limit
next_beat = time.time() + JOB.get("heartbeat_s", 300)


def last_line(path):
    try:
        with open(path, "rb") as f:
            f.seek(max(0, os.path.getsize(path) - 4096))
            lines = [x for x in f.read().decode(errors="replace").splitlines() if x.strip()]
        return lines[-1][:300] if lines else ""
    except OSError:
        return ""


while True:
    alive = [t for t in trainers if t[0].poll() is None]
    if time.time() >= next_beat:  # g21: the trainers log to files, so a stalled run showed nothing in the live log
        next_beat += JOB.get("heartbeat_s", 300)
        for w in range(n_workers):
            log(f"heartbeat w{w}:", last_line(f"{WORK}/train_w{w}.log"))
        if n_gpu:
            log("heartbeat gpu:", last_line(f"{WORK}/gpu_util.csv"))
    if alive and time.time() > deadline:
        log("deadline reached; killing trainers", [t[2] for t in alive])
        mark("deadline", alive=[t[2] for t in alive])
        for t in alive:
            os.killpg(t[0].pid, 9)  # the shell and the trainer under it
        alive = []
    ready = []
    for cid in cands:
        s = f"{WORK}/gen/cands/{cid}/train_summary.json"
        if cid not in done and os.path.exists(s):
            ready.append(cid)
    progressed = False
    for cid in ready:
        try:
            summ = json.load(open(f"{WORK}/gen/cands/{cid}/train_summary.json"))
        except json.JSONDecodeError:  # still being written; retry on a later poll, give up after ~5 min
            bad_reads[cid] = bad_reads.get(cid, 0) + 1
            if bad_reads[cid] < 20 and alive:
                continue
            summ = {"status": "unreadable_summary"}
        done.add(cid)
        progressed = True
        mark("trained", cid=cid, status=summ.get("status"), calib_dev=(summ.get("calib_dev") or {}).get("accuracy"))
        log(cid, "trained:", summ.get("status"), (summ.get("calib_dev") or {}).get("accuracy"))
        if summ.get("status") == "ok" and JOB.get("gate", True):
            busy = sum(1 for t in trainers if t[0].poll() is None)
            gate(cid, cands[cid], max(1, CPUS - busy * JOB.get("cpus_per_trainer", 1)))
    if not alive and len(done) == len(cands):
        break
    if not alive and not progressed:
        missing = [c for c in cands if c not in done]
        log("trainers finished without summaries for", missing)
        break
    if not progressed:
        time.sleep(15)
def recipe_ratchets() -> None:
    """rev. 2: one ratchet per recipe, all its trained runs against the staged baseline seeds (best/seeds/*) and the
    JevBench anchor (best/anchor/*), same immutable scripts/ratchet.py; ratchet/<recipe>.json carries "against"."""
    groups = {}
    for c in JOB["cands"]:
        if os.path.exists(f"{WORK}/gate1/{c['cid']}/preds_{TIER}_s0.jsonl") and c.get("targets"):
            groups.setdefault(c["recipe"], []).append(c)
    seeds = sorted(glob.glob(f"{best}/seeds/*/"))
    anchor = sorted(glob.glob(f"{best}/anchor/*/jev"))
    to = f"timeout {JOB.get('eval_timeout_s', 1800)}"
    os.makedirs(f"{WORK}/ratchet", exist_ok=True)
    for name, cs in groups.items():
        if len(cs) < 2:
            continue
        t = time.time()
        a_preds = ",".join(f"{sd}gate1_preds.jsonl" for sd in seeds)
        b_preds = ",".join(f"{WORK}/gate1/{c['cid']}/preds_{TIER}_s0.jsonl" for c in cs)
        cmd = (f"cd {CODE} && {to} {PY} scripts/ratchet.py --id {name} --target {','.join(cs[0]['targets'])} "
               f"--gate1 {gate1} --a-gate1 {a_preds} --b-gate1 {b_preds} --out {WORK}/ratchet/{name}.json")
        if JOB.get("jevbench"):
            a_jev = ",".join(f"{sd}jev" for sd in seeds)
            b_jev = ",".join(f"{WORK}/jevbench/{c['cid']}/{TIER}-C" for c in cs)
            cmd += f" --a-jev {a_jev} --b-jev {b_jev}"
            if anchor:
                cmd += f" --jev-anchor {','.join(anchor)}"
        sh(cmd, f"{WORK}/ratchet_{name}.log", env, check=False)
        r = f"{WORK}/ratchet/{name}.json"
        if os.path.exists(r):
            d = json.load(open(r))
            d["against"] = JOB.get("best_id")
            json.dump(d, open(r, "w"), indent=1, default=float)
        mark("recipe_ratchet", recipe=name, runs=len(cs), seconds=round(time.time() - t, 1))


if JOB.get("by_recipe"):
    recipe_ratchets()
for p, lf, cids in trainers:
    lf.close()
    mark("trainer_exit", cids=cids, rc=p.returncode)
if util:
    util.terminate()
gen = []
for w in range(n_workers):
    f = f"{WORK}/gen/generation_w{w}.json"
    gen += json.load(open(f)) if os.path.exists(f) else []
order = {c["cid"]: i for i, c in enumerate(JOB["cands"])}
gen.sort(key=lambda r: order.get(r["cid"], 1e9))
json.dump(gen, open(f"{WORK}/gen/generation.json", "w"), indent=1, default=float)
mark("done")
VCMD = "import torch, sys; print(torch.__version__, torch.version.cuda, sys.version.split()[0])"
versions = subprocess.run([PY, "-c", VCMD], capture_output=True, text=True).stdout.split()
json.dump({"job": JOB, "gpus": n_gpu, "workers": n_workers, "cpus": CPUS, "timeline": TIMELINE,
           "env": {"torch": versions[:1], "cuda": versions[1:2], "python": versions[2:3],
                   "backbone": JOB["backbone"], "backbone_revision": JOB.get("backbone_revision")}},
          open(f"{WORK}/timeline.json", "w"), indent=1, default=float)
log("done")
