"""Testing phase 1: self-run JevBench public items against a local MayaZ server (unofficial).

Usage: python scripts/jevbench_run.py --tier mayaz-17m --setting A|C|G [--limit N] [--jevbench DIR] [--release DIR]
           [--out-root DIR]
  A = Render-free limits (systemd cgroup MemoryMax 512M, CPUQuota 10%; needs systemd, so local only),
  C = one uncapped CPU core (ONNX Runtime CPU kernels: exactly what Render runs),
  G = GPU (MAYAZ_EP=cuda, onnxruntime-gpu; evaluation only). One ONNX thread on CPU.
The server serves the released artifact (release/<tier>/), and JevBench's own CLI (adapter `typesafe`, POST
/v1/systemone) drives it serially, one decision per request. Its results / raw / ledger go to
<out-root>/<tier>-<setting>/ (default runs/jevbench; fresh each run, outside the JevBench checkout). The server's
VmRSS / VmHWM are sampled every 0.5 s into memory.json.
Every log line is labelled: "Self-run on JevBench public items, unofficial".
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

LABEL = "Self-run on JevBench public items, unofficial"
SERVED = {"mayaz-17m": "mayaz_fp32.onnx", "mayaz-32m": "mayaz_fp32.onnx", "mayaz-68m": "mayaz_int8_embed8.onnx"}
TASKS = ",".join(f"datasets/public/{f}.jsonl" for f in ("original", "easy", "hard"))


def mem(pid: int) -> dict:
    d = {}
    for line in open(f"/proc/{pid}/status"):
        if line.startswith(("VmRSS", "VmHWM")):
            k, v = line.split(":")
            d[k] = round(int(v.split()[0]) / 1024, 1)
    return d


def server_pid() -> int:
    """The python process serving uvicorn (under the systemd-run wrapper in setting A)."""
    for _ in range(50):
        out = subprocess.run(["pgrep", "-f", "uvicorn app.main:app"], capture_output=True, text=True).stdout.split()
        if out:
            return int(out[-1])
        time.sleep(0.2)
    raise RuntimeError("server process not found")


def log(msg: str) -> None:
    print(f"[{LABEL}] {msg}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tier", required=True, choices=sorted(SERVED))
    ap.add_argument("--setting", required=True, choices=["A", "C", "G"])
    ap.add_argument("--jevbench", default="/home/red/jevbench-src")
    ap.add_argument("--release", default="release")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--port", type=int, default=8790)
    ap.add_argument("--out-root", default=str(ROOT / "runs" / "jevbench"))
    a = ap.parse_args()
    rel, jb = (ROOT / a.release).resolve() / a.tier, Path(a.jevbench)
    out = Path(a.out_root) / f"{a.tier}-{a.setting}"
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    env = {**os.environ, "PYTHONPATH": f"{ROOT / 'server'}:{ROOT / 'src'}", "OMP_NUM_THREADS": "1",
           "MALLOC_ARENA_MAX": "2", "MAYAZ_MODEL": str(rel / SERVED[a.tier]),
           "MAYAZ_TOKENIZER": str(rel / "tokenizer.json"), "MAYAZ_TEMPERATURES": str(rel / "temperatures.json"),
           "MAYAZ_EP": "cuda" if a.setting == "G" else "cpu"}
    uv = [sys.executable, "-m", "uvicorn", "app.main:app", "--host", "127.0.0.1", "--port", str(a.port),
          "--workers", "1", "--no-access-log"]
    cmd = (["systemd-run", "--user", "--scope", "--quiet", "-p", "MemoryMax=512M", "-p", "MemorySwapMax=0",
            "-p", "CPUQuota=10%", *uv] if a.setting == "A" else uv)
    log(f"{a.tier} setting {a.setting}: serving {SERVED[a.tier]}")
    t0 = time.time()
    srv = subprocess.Popen(cmd, env=env, cwd=ROOT / "server", stdout=open(out / "server.log", "w"),
                           stderr=subprocess.STDOUT, start_new_session=True)
    samples, stop = [], threading.Event()
    try:
        while True:
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{a.port}/healthz", timeout=2)
                break
            except OSError:
                if srv.poll() is not None or time.time() - t0 > 600:
                    raise SystemExit("server did not start: " + (out / "server.log").read_text()[-2000:]) from None
                time.sleep(0.5)
        startup = time.time() - t0
        pid = server_pid()

        def sample() -> None:
            while not stop.is_set():
                try:
                    samples.append({"t": round(time.time() - t0, 1), **mem(pid)})
                except OSError:
                    return
                stop.wait(0.5)

        threading.Thread(target=sample, daemon=True).start()
        run = [sys.executable, "-m", "jevbench.cli", "run", "--tasks", TASKS, "--adapter", "typesafe",
               "--endpoint", f"http://127.0.0.1:{a.port}", "--key-env", "", "--model", a.tier,
               "--cost-basis", "self_hosted_cpu_no_billing", "--reserve-usd", "0", "--cap-usd", "0",
               "--delay-s", "0", "--run-label", f"{LABEL} ({a.tier}, setting {a.setting})",
               "--results", str(out / "results.jsonl"), "--raw-dir", str(out / "raw"),
               "--ledger", str(out / "ledger.jsonl"), *(["--limit", str(a.limit)] if a.limit else [])]
        t1 = time.time()
        r = subprocess.run(run, cwd=jb, capture_output=True, text=True)
        (out / "run.log").write_text(f"{LABEL}\n{r.stdout}\n{r.stderr}")
        if r.returncode:
            raise SystemExit(f"jevbench run failed ({r.returncode}):\n{r.stderr[-3000:]}")
        wall = time.time() - t1
    finally:
        stop.set()
        os.killpg(srv.pid, signal.SIGTERM)
        srv.wait(timeout=30)
    s = subprocess.run([sys.executable, "-m", "jevbench.cli", "summarize", "--tasks", TASKS, "--results",
                        str(out / "results.jsonl"), "--public-export", str(out / "summary.json")],
                       cwd=jb, capture_output=True, text=True)
    (out / "summarize.log").write_text(f"{LABEL}\n{s.stdout}\n{s.stderr}")
    if s.returncode:
        raise SystemExit(f"jevbench summarize failed:\n{s.stderr[-3000:]}")
    (out / "memory.json").write_text(json.dumps({"label": LABEL, "tier": a.tier, "setting": a.setting,
                                                 "startup_s": round(startup, 1), "run_wall_s": round(wall, 1),
                                                 "samples": samples}))
    log(f"done in {wall:.0f} s; peak VmHWM {max((x['VmHWM'] for x in samples), default=-1)} MB; {out}")


if __name__ == "__main__":
    main()
