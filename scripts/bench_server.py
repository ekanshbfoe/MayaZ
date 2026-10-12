"""M4.3 / M4.5: run the real server under Render-free limits and measure latency, memory and parity.

Usage: python scripts/bench_server.py --model artifacts/onnx/mayaz_int8.onnx \
           --temps server/artifacts/temperatures-mayaz-32m.json
           [--n 200] [--cpu 10%] [--mem 512M] --out runs/bench_int8.json
The server runs in a systemd user scope (MemoryMax, CPUQuota: the cgroup equivalent of docker --cpus=0.1 -m 512m),
with uvicorn --workers 1. Requests are bucket-stratified calib items, sent one at a time.
Reports p50/p95 latency per bucket, RSS and VmHWM after load / after request 50 / after the last request, and
max |dp| against the in-process reference pipeline (same model, same temperatures) for the first 100 requests.
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
import urllib.request
from collections import defaultdict
from pathlib import Path

import numpy as np

from mayaz.model.render import TOKENIZER_PATH, TextEncoder, collate, render_item
from mayaz.runtime import Session, bucket, softmax, temperature_for
from mayaz.text import option_text

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from export_onnx import sample  # noqa: E402


def to_request(item: dict) -> dict:
    opts = []
    for o in item["options"]:
        base = option_text(item["type"], o["key"], None)
        if o["text"] == base:
            d = None
        elif o["text"].startswith(base + ": "):
            d = o["text"][len(base) + 2:]
        else:
            d = o["text"]
        if option_text(item["type"], o["key"], d) != o["text"]:
            return {}
        opts.append({"key": o["key"], "description": d})
    return {"type": item["type"], "state": item["state"], "question": item["question"], "options": opts}


def post(url: str, body: dict) -> tuple[dict, float]:
    req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    t = time.perf_counter()
    with urllib.request.urlopen(req, timeout=600) as r:
        out = json.loads(r.read())
    return out, time.perf_counter() - t


def mem(pid: int) -> dict:
    d = {}
    for line in open(f"/proc/{pid}/status"):
        if line.startswith(("VmRSS", "VmHWM")):
            k, v = line.split(":")
            d[k] = round(int(v.split()[0]) / 1024, 1)
    return d


def server_pid(scope_pid: int) -> int:
    """The python process under the systemd-run wrapper."""
    for _ in range(50):
        out = subprocess.run(["pgrep", "-f", "uvicorn app.main:app"], capture_output=True, text=True).stdout.split()
        if out:
            return int(out[-1])
        time.sleep(0.2)
    raise RuntimeError("server process not found")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--temps", required=True)
    ap.add_argument("--items", default="data/mayaz_v1/calib_holdout.jsonl")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--cpu", default="10%")
    ap.add_argument("--mem", default="512M")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    items = [it for it in sample([json.loads(x) for x in open(ROOT / a.items)], a.n * 2, seed=1)
             if to_request(it)]
    rng = np.random.default_rng(0)
    items = [items[i] for i in rng.permutation(len(items))[: a.n]]
    env = {**os.environ, "PYTHONPATH": f"{ROOT / 'server'}:{ROOT / 'src'}", "OMP_NUM_THREADS": "1",
           "MALLOC_ARENA_MAX": "2", "MAYAZ_MODEL": str(Path(a.model).resolve()),
           "MAYAZ_TOKENIZER": str(TOKENIZER_PATH), "MAYAZ_TEMPERATURES": str(Path(a.temps).resolve())}
    cmd = ["systemd-run", "--user", "--scope", "--quiet", "-p", f"MemoryMax={a.mem}", "-p", "MemorySwapMax=0",
           "-p", f"CPUQuota={a.cpu}", sys.executable, "-m", "uvicorn", "app.main:app", "--host", "127.0.0.1",
           "--port", str(a.port), "--workers", "1", "--no-access-log"]
    t0 = time.time()
    proc = subprocess.Popen(cmd, env=env, cwd=ROOT / "server", stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, start_new_session=True)
    base = f"http://127.0.0.1:{a.port}"
    try:
        while True:
            try:
                urllib.request.urlopen(base + "/healthz", timeout=2)
                break
            except OSError:
                if proc.poll() is not None or time.time() - t0 > 600:
                    raise RuntimeError("server did not start:\n" + proc.stdout.read()) from None
                time.sleep(0.5)
        load_s = time.time() - t0
        pid = server_pid(proc.pid)
        m_load = mem(pid)
        ready = post_get(base + "/readyz")
        lat, preds, m50 = defaultdict(list), [], None
        for i, it in enumerate(items):
            r, dt = post(base + "/decide", to_request(it))
            lat[bucket(len(it["options"]))].append(dt)
            preds.append(r)
            if i + 1 == 50:
                m50 = mem(pid)
        m_end = mem(pid)
    finally:
        os.killpg(proc.pid, signal.SIGTERM)
        proc.wait(timeout=30)
    sess = Session(a.model, threads=2)
    temps = json.loads(Path(a.temps).read_text())
    tok = TextEncoder()
    dp, agree = 0.0, []
    for it, r in list(zip(items, preds, strict=True))[:100]:
        z = sess.logits(collate([render_item(it, tok)]))[0]
        p = softmax(z, temperature_for(temps, it["type"], len(z)))
        q = np.array([r["probabilities"][o["key"]] for o in it["options"]])
        dp = max(dp, float(np.abs(p - q).max()))
    for it, r in zip(items, preds, strict=True):
        agree.append(r["choice"] == it["gold"])
    pct = {b: {"n": len(v), "p50_ms": round(1000 * float(np.percentile(v, 50))),
               "p95_ms": round(1000 * float(np.percentile(v, 95)))} for b, v in sorted(lat.items())}
    all_l = [x for v in lat.values() for x in v]
    rep = {"model": a.model, "model_mb": round(Path(a.model).stat().st_size / 2**20, 1), "limits":
           {"cpu": a.cpu, "mem": a.mem}, "n": len(items), "startup_s": round(load_s, 1), "ready": ready,
           "mem_after_load": m_load, "mem_after_50": m50, "mem_after_all": m_end,
           "rss_growth_50_to_end_mb": round(m_end["VmRSS"] - m50["VmRSS"], 1) if m50 else None,
           "latency": pct, "latency_all": {"p50_ms": round(1000 * float(np.percentile(all_l, 50))),
                                           "p95_ms": round(1000 * float(np.percentile(all_l, 95)))},
           "parity_max_abs_dp_100": dp, "accuracy_vs_gold": float(np.mean(agree))}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))


def post_get(url: str) -> dict:
    with urllib.request.urlopen(url, timeout=600) as r:
        return json.loads(r.read())


if __name__ == "__main__":
    main()
