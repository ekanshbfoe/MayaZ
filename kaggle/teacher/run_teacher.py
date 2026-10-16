"""Kaggle job: label MayaZ teacher_requests.jsonl with Kev-4B (open weights, Apache-2.0) on a free GPU.

Inputs (attached private dataset): teacher_requests.jsonl, teacher.py, job.json ({"mode": "pilot"|"full", "n": 500,
"smoke": N - label the first N rows one by one first and stop on any failure}).
Outputs (/kaggle/working): teacher_<mode>.jsonl ({row_id, probs, ms}), errors.jsonl, summary.json, server.log.
"""
import concurrent.futures as cf
import glob
import json
import os
import subprocess
import sys
import time
import urllib.request

T0 = time.time()
KEV_COMMIT = "2ecafc49fe1e8945cd600443e6c04c1cf0b3a78f"
KEV_RUN = "jaredpalmer/kev-4b"
PORT = 8008
WORK = "/kaggle/working"
TIME_BUDGET_S = 11 * 3600  # stop labelling before Kaggle's 12 h session limit, keeping partial output


def log(*a):
    print(f"[{time.time() - T0:7.0f}s]", *a, flush=True)


def sh(cmd, **kw):
    log("$", cmd)
    return subprocess.run(cmd, shell=True, check=True, **kw)


inp = os.path.dirname(glob.glob("/kaggle/input/**/teacher_requests.jsonl", recursive=True)[0])
sys.path.insert(0, inp)
import teacher  # noqa: E402

job = json.load(open(os.path.join(inp, "job.json")))
mode, concurrency = job["mode"], int(job.get("concurrency", 2))  # per GPU; 8 on one T4 ran out of memory
rows = [json.loads(line) for line in open(os.path.join(inp, "teacher_requests.jsonl"))]
if mode == "pilot":
    rows = teacher.pilot_sample(rows, int(job.get("n", 500)), seed=0)
log(f"mode={mode} rows={len(rows)} concurrency={concurrency}")
sh("nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv")

# Kev install (pinned commit) and server start
sh("pip install -q uv")
sh(f"git clone -q https://github.com/jaredpalmer/kev.git /tmp/kev && cd /tmp/kev && git checkout -q {KEV_COMMIT}")
sh("cd /tmp/kev && uv sync -q --extra serve")
try:
    sh("cd /tmp/kev && uv pip install -q flash-linear-attention==0.5.2")  # the version kev/fused_qwen35.py pins
    fla = True
except subprocess.CalledProcessError:
    fla = False
dtype = job.get("dtype", "fp16")  # T4 has no native bf16
n_gpu = int(subprocess.run("nvidia-smi -L | wc -l", shell=True, capture_output=True, text=True).stdout.strip() or 1)
ports = [PORT + g for g in range(n_gpu)]
servers = []
for g, port in enumerate(ports):  # one server per GPU; the 4B model does not fit twice on one 15 GB T4
    env = dict(os.environ, KEV_DTYPE=dtype, KEV_TRUNCATE_STATES="1", CUDA_VISIBLE_DEVICES=str(g),
               KEV_CUDA_GRAPHS="0", KEV_PREFIX_CACHE="0", PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
    lf = open(f"{WORK}/server{g}.log", "w")
    servers.append(subprocess.Popen(
        f"cd /tmp/kev && uv run --extra serve python -m kev.serve --run {KEV_RUN} --port {port} --device cuda",
        shell=True, stdout=lf, stderr=subprocess.STDOUT, env=env))
    if g == 0:
        time.sleep(60)  # let the first server populate the HF cache before the second reads it


def post(body, port, timeout=600):
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/systemone", data=json.dumps(body).encode(),
                                 headers={"content-type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


deadline = time.time() + 45 * 60
for g, (port, server) in enumerate(zip(ports, servers, strict=True)):
    while True:
        if server.poll() is not None:
            raise SystemExit("kev.serve exited:\n" + open(f"{WORK}/server{g}.log").read()[-4000:])
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=5).read()
            break
        except Exception:
            if time.time() > deadline:
                raise SystemExit("kev.serve not ready after 45 min") from None
            time.sleep(10)
log(f"{len(ports)} server(s) ready")
t_ready = time.time() - T0


_next = iter(range(10**12))


def label(r, attempts=3):
    port = ports[next(_next) % len(ports)]
    t = time.time()
    for a in range(attempts):
        try:
            resp = post(teacher.build_request(r), port)
            break
        except Exception:
            if a == attempts - 1:
                raise
            time.sleep(5 * (a + 1))
    return {"row_id": r["row_id"], "probs": teacher.parse_response(r, resp), "ms": round((time.time() - t) * 1000)}


smoke = int(job.get("smoke", 0))
if smoke:  # smoke test: the first rows one by one; any failure stops the job before the GPU time is spent
    for r in rows[:smoke]:
        try:
            label(r)
        except Exception as e:
            raise SystemExit(f"smoke test failed on {r['row_id']}: {e!r}") from None
    log(f"smoke test passed on {smoke} rows")

out_path = f"{WORK}/teacher_{mode}.jsonl"
done, errors, t_label = 0, [], time.time()
with open(out_path, "w") as out, open(f"{WORK}/errors.jsonl", "w") as err, \
        cf.ThreadPoolExecutor(concurrency * len(ports)) as ex:
    futs = {}
    it = iter(rows)
    stopped = False

    def submit_next():
        r = next(it, None)
        if r is not None:
            futs[ex.submit(label, r)] = r

    for _ in range(concurrency * len(ports) * 2):
        submit_next()
    while futs:
        fin, _ = cf.wait(list(futs), return_when=cf.FIRST_COMPLETED)
        for f in fin:
            r = futs.pop(f)
            try:
                out.write(json.dumps(f.result()) + "\n")
                done += 1
            except Exception as e:  # keep going; failures are reported, never silently dropped
                errors.append(r["row_id"])
                err.write(json.dumps({"row_id": r["row_id"], "error": repr(e)[:500]}) + "\n")
            if not stopped and time.time() - T0 > TIME_BUDGET_S:
                stopped = True
                log("time budget reached; draining in-flight requests")
            if not stopped:
                submit_next()
        if done and done % 500 == 0:
            out.flush()
            log(f"labelled {done}/{len(rows)}  {done / (time.time() - t_label):.2f} rows/s")

elapsed = time.time() - t_label
summary = {"mode": mode, "rows": len(rows), "labelled": done, "errors": len(errors), "dtype": dtype,
           "fla_installed": fla, "kev_commit": KEV_COMMIT, "kev_run": KEV_RUN,
           "concurrency_per_gpu": concurrency, "servers": len(ports),
           "oom_errors": sum(open(f"{WORK}/server{g}.log").read().count("OutOfMemoryError")
                             for g in range(len(ports))),
           "startup_s": round(t_ready), "label_s": round(elapsed), "rows_per_s": round(done / max(elapsed, 1e-9), 3),
           "gpu": subprocess.run("nvidia-smi --query-gpu=name --format=csv,noheader", shell=True,
                                 capture_output=True, text=True).stdout.strip()}
json.dump(summary, open(f"{WORK}/summary.json", "w"), indent=1)
log(json.dumps(summary))
for s in servers:
    s.terminate()
