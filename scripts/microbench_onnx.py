"""Phase 0.5 microbenchmark: peak memory and latency of the served ONNX model at longer render budgets.

Usage: python scripts/microbench_onnx.py --model M.onnx [--positions 512,1024,1536] [--k 2,20,64] [--cells P:K,...]
           [--max-tokens 1536] [--cpu 10%] [--mem 512M] [--runs 4] --out runs/microbench.json
Every (positions, K) cell runs in its own process inside a systemd user scope (MemoryMax, CPUQuota: the Render-free
limits), with ORT single-threaded as in the server (mayaz.runtime.Session). The item is synthetic: a long state
(no benchmark text) and K options of ~40 tokens, rendered by the real render_item with RenderConfig(max_positions=P,
max_tokens). Reports the rendered sequence length, VmHWM after load and after the runs, and latency per forward.
Gate (rev. 2 roadmap 0.5): VmHWM < 360 MB at (1,536, 64).
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

CHILD = r"""
import json, sys, time
from mayaz.model.render import RenderConfig, TextEncoder, collate, render_item
from mayaz.runtime import Session
model, pos, k, max_tokens, runs = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
def hwm():
    for line in open("/proc/self/status"):
        if line.startswith("VmHWM"):
            return int(line.split()[1]) / 1024
words = "the agent must check the policy clause before it approves any refund request for the customer".split()
state = " ".join(words[i % len(words)] for i in range(10000))  # past the 7,999-position backbone limit
opts = [{"key": f"o{i}", "text": f"option {i}: " + " ".join(words[(i + j) % len(words)] for j in range(30))}
        for i in range(k)]
item = {"type": "choice", "state": state, "question": "Which option should the agent take?", "options": opts}
tok = TextEncoder()
r = render_item(item, tok, RenderConfig(max_positions=pos, max_tokens=max_tokens))
batch = collate([r], tok.pad_id)
sess = Session(model)
after_load = hwm()
lat = []
for _ in range(runs):
    t = time.perf_counter()
    sess.logits(batch)
    lat.append(time.perf_counter() - t)
lat.sort()
rss = [int(x.split()[1]) / 1024 for x in open("/proc/self/status") if x.startswith("VmRSS")][0]
print(json.dumps({"positions": pos, "k": k, "seq_len": len(r.input_ids), "allocator": sess.allocator,
                  "vmrss_end_mb": round(rss, 1), "max_position_id": max(r.position_ids),
                  "state_tokens": r.state_len, "vmhwm_after_load_mb": round(after_load, 1),
                  "vmhwm_mb": round(hwm(), 1), "latency_s_median": round(lat[len(lat) // 2], 2),
                  "latency_s_max": round(lat[-1], 2)}))
"""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--positions", default="512,1024,1536")
    ap.add_argument("--k", default="2,20,64")
    ap.add_argument("--max-tokens", type=int, default=1536)
    ap.add_argument("--cpu", default="10%")
    ap.add_argument("--mem", default="512M")
    ap.add_argument("--runs", type=int, default=4)
    ap.add_argument("--cells", default="", help="explicit positions:K cells, e.g. 128:2,512:20 (overrides the grid)")
    ap.add_argument("--no-scope", action="store_true",
                    help="no systemd scope (e.g. Kaggle): VmHWM is measured, the limits are not enforced")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    cells = []
    grid = ([tuple(map(int, c.split(":"))) for c in a.cells.split(",")] if a.cells else
            [(pos, k) for pos in map(int, a.positions.split(",")) for k in map(int, a.k.split(","))])
    for pos, k in grid:
        scope = [] if a.no_scope else ["systemd-run", "--user", "--scope", "--quiet", "-p",
                                       f"MemoryMax={a.mem}", "-p", "MemorySwapMax=0", "-p", f"CPUQuota={a.cpu}"]
        cmd = [*scope, sys.executable, "-c", CHILD, a.model, str(pos), str(k), str(a.max_tokens), str(a.runs)]
        p = subprocess.run(cmd, capture_output=True, text=True, env={"PYTHONPATH": str(ROOT / "src"),
                                                                    "OMP_NUM_THREADS": "1", "PATH": "/usr/bin:/bin",
                                                                    **_user_env()})
        cell = (json.loads(p.stdout.strip().splitlines()[-1]) if p.returncode == 0 and p.stdout.strip()
                else {"positions": pos, "k": k, "error": (p.stderr or "")[-400:], "returncode": p.returncode})
        print(json.dumps(cell), flush=True)
        cells.append(cell)
    gate = next((c for c in cells if c.get("positions") == 1536 and c.get("k") == 64), None)
    limits = {"enforced": False} if a.no_scope else {"cpu": a.cpu, "mem": a.mem}
    res = {"model": a.model, "limits": limits, "max_tokens": a.max_tokens, "cells": cells,
           "gate_1536_64": {"vmhwm_mb": gate and gate.get("vmhwm_mb"), "limit_mb": 360,
                            "pass": bool(gate and gate.get("vmhwm_mb", 1e9) < 360)}}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1))
    print(json.dumps(res["gate_1536_64"]))


def _user_env() -> dict:
    import os
    # MAYAZ_ORT_ALLOCATOR: the cell measures the allocator policy the server runs (P1 since 2026-10-31)
    return {k: os.environ[k] for k in ("HOME", "XDG_RUNTIME_DIR", "DBUS_SESSION_BUS_ADDRESS", "MAYAZ_ORT_ALLOCATOR")
            if k in os.environ}


if __name__ == "__main__":
    main()
