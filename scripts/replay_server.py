"""Fable C2 / C11: replay mixed-shape requests through the real server and log memory and latency per request.

Usage: python scripts/replay_server.py --release DIR[,DIR...] --pool data/mayaz_v2_17m/train_r6_kd.jsonl
           [--orders 4] [--passes 2] [--variants deployed,mmap64k,p1] [--max-positions L] [--drift N] --out OUT.json
A release DIR holds mayaz_fp32.onnx, tokenizer.json, temperatures.json and render.json (the server reads render.json
next to the model). Each (release, allocator variant, order) gets a fresh server (uvicorn --workers 1, one ONNX
thread, MALLOC_ARENA_MAX=2 as deployed; setting C: one uncapped core, no cgroup, so latency is not Render's).
Requests are synthetic shapes built from training-pool states only (no evaluation item is read): state length
{500, 2,000, 4,000, 8,000 chars} x K {2, 5, 20, 64} x option description {none, ~200 chars}, sent `passes` times in
`orders` orders (ascending, descending, then seeded shuffles), so a shape's peak can be read against what came before
it. After each request the server's VmHWM / VmRSS are read from /proc and its token count from its own log line.
Variants: deployed = the server's defaults (P1 since 2026-10-31; before it, arena off); arena_off = the pre-P1
server; all run MALLOC_ARENA_MAX=2; mmap64k = also MALLOC_MMAP_THRESHOLD_=65536 and MALLOC_TRIM_THRESHOLD_=0
(large buffers mmapped and returned on free); p1 = 32M roadmap 0.4 policy P1 in ONNX Runtime (MAYAZ_ORT_ALLOCATOR=p1:
arena on, kSameAsRequested, shrunk after every run, initializers outside the arena). --max-positions serves each
release at that render max_positions (the length probe's L) through a copy of render.json. --drift N replaces the
orders with one run of N seeded random shapes (32M roadmap 0.4 drift check: VmRSS slope after request 200).
Aggregates only: shapes, token counts, MB and ms; no text is written.
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import re
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CHARS, KS, DESCS = (500, 2000, 4000, 8000), (2, 5, 20, 64), (0, 200)
VARIANTS = {"deployed": {}, "arena_off": {"MAYAZ_ORT_ALLOCATOR": "off"},
            "mmap64k": {"MALLOC_MMAP_THRESHOLD_": "65536", "MALLOC_TRIM_THRESHOLD_": "0"},
            "p1": {"MAYAZ_ORT_ALLOCATOR": "p1"}}
BUDGET_MB = 400.0
TOKENS = re.compile(r"decide k=(\d+) tokens=(\d+)")


def texts(pool: Path, n: int = 4000) -> list[str]:
    out = []
    for line in open(pool):
        s = json.loads(line)["state"]
        if isinstance(s, str) and len(s) > 40:
            out.append(s)
            if len(out) >= n:
                break
    return out


def shapes(chars: tuple[int, ...] = CHARS) -> list[dict]:
    return [{"chars": c, "k": k, "desc": d} for c, k, d in itertools.product(chars, KS, DESCS)]


def request(shape: dict, pool: list[str], rng: np.random.Generator) -> dict:
    state = ""
    while len(state) < shape["chars"]:
        state += pool[int(rng.integers(len(pool)))] + "\n"
    opts = []
    for i in range(shape["k"]):
        d = None
        if shape["desc"]:
            d = pool[int(rng.integers(len(pool)))][: shape["desc"]].strip() or None
        opts.append({"key": f"option_{i}", "description": d})
    return {"type": "choice", "state": state[: shape["chars"]], "question": "Which option applies?", "options": opts}


def orders(n: int, base: list[dict]) -> dict[str, list[int]]:
    size = [s["chars"] * 4 + s["k"] * (60 + s["desc"]) for s in base]  # a rough length proxy, only for sorting
    asc = sorted(range(len(base)), key=lambda i: size[i])
    out = {"ascending": asc, "descending": asc[::-1]}
    for j in range(max(0, n - 2)):
        out[f"shuffle{j}"] = [int(i) for i in np.random.default_rng(j).permutation(len(base))]
    return dict(list(out.items())[:n])


def mem(pid: int) -> dict:
    d = {}
    for line in open(f"/proc/{pid}/status"):
        if line.startswith(("VmRSS", "VmHWM")):
            k, v = line.split(":")
            d[k] = round(int(v.split()[0]) / 1024, 1)
    return d


def post(url: str, body: dict) -> float:
    req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    t = time.perf_counter()
    with urllib.request.urlopen(req, timeout=600) as r:
        r.read()
    return time.perf_counter() - t


def serve(release: Path, variant: str, port: int, log: Path) -> subprocess.Popen:
    env = {**os.environ, "PYTHONPATH": f"{ROOT / 'server'}:{ROOT / 'src'}", "OMP_NUM_THREADS": "1",
           "MALLOC_ARENA_MAX": "2", **VARIANTS[variant], "MAYAZ_MODEL": str(release / "mayaz_fp32.onnx"),
           "MAYAZ_TOKENIZER": str(release / "tokenizer.json"),
           "MAYAZ_TEMPERATURES": str(release / "temperatures.json"), "MAYAZ_EP": "cpu"}
    cmd = [sys.executable, "-m", "uvicorn", "app.main:app", "--host", "127.0.0.1", "--port", str(port),
           "--workers", "1", "--no-access-log"]
    srv = subprocess.Popen(cmd, env=env, cwd=ROOT / "server", stdout=open(log, "w"), stderr=subprocess.STDOUT,
                           start_new_session=True)
    t0 = time.time()
    while True:
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/healthz", timeout=2)
            return srv
        except OSError:
            if srv.poll() is not None or time.time() - t0 > 600:
                raise SystemExit("server did not start: " + log.read_text()[-2000:]) from None
            time.sleep(0.5)


def run_one(release: Path, variant: str, order: list[int], reqs: list[dict], base: list[dict], passes: int,
            port: int, log: Path) -> dict:
    srv = serve(release, variant, port, log)
    try:
        pid = srv.pid  # uvicorn runs in the Popen'd python itself (no wrapper here)
        m0 = mem(pid)
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/model", timeout=60) as r:
            memcap = json.loads(r.read()).get("memcap")
        rows = []
        for p in range(passes):
            for i in order:
                ms = 1000 * post(f"http://127.0.0.1:{port}/decide", reqs[i])
                rows.append({"pass": p, "shape": i, **base[i], "ms": round(ms, 1), **mem(pid)})
    finally:
        os.killpg(srv.pid, signal.SIGTERM)
        srv.wait(timeout=30)
    toks = [int(t) for _, t in TOKENS.findall(log.read_text())]
    if len(toks) != len(rows):
        raise SystemExit(f"{len(toks)} server log lines for {len(rows)} requests")
    prev = m0["VmHWM"]
    for r, t in zip(rows, toks, strict=True):
        r["tokens"], r["hwm_gain"] = t, round(r["VmHWM"] - prev, 1)
        prev = r["VmHWM"]
    return {"after_load": m0, "peak_hwm": max(r["VmHWM"] for r in rows), "rows": rows, "memcap": memcap}


def at_length(rel: Path, max_positions: int, root: Path) -> Path:
    """A view of release `rel` whose render.json serves at `max_positions` (other files linked, not copied)."""
    d = root / f"{rel.parent.name}_L{max_positions}" / rel.name
    d.mkdir(parents=True, exist_ok=True)
    for f in ("mayaz_fp32.onnx", "tokenizer.json", "temperatures.json"):
        if not (d / f).exists():
            (d / f).symlink_to((rel / f).resolve())
    cfg = json.loads((rel / "render.json").read_text())
    (d / "render.json").write_text(json.dumps({**cfg, "max_positions": max_positions}))
    return d


def with_curve(rel: Path, curve: Path, root: Path) -> Path:
    """A view of release `rel` with memcurve.json beside the model (the server's dynamic token cap reads it)."""
    if not (rel / "mayaz_fp32.onnx").exists():
        raise SystemExit(f"no model in release {rel}")
    d = root / f"{rel.parent.name}_memcap" / rel.name
    d.mkdir(parents=True, exist_ok=True)
    for f in ("mayaz_fp32.onnx", "tokenizer.json", "temperatures.json", "render.json"):
        if (rel / f).exists() and not (d / f).exists():
            (d / f).symlink_to((rel / f).resolve())
    (d / "memcurve.json").write_text(Path(curve).read_text())
    return d


def drift_order(n: int, n_shapes: int, seed: int = 1) -> list[int]:
    """n requests over every shape: each shape once (shuffled), then seeded random draws."""
    rng = np.random.default_rng(seed)
    return [int(i) for i in rng.permutation(n_shapes)] + [int(i) for i in rng.integers(0, n_shapes, n - n_shapes)]


def drift(rows: list[dict], warm: int = 200) -> dict | None:
    """RSS slope (MB per 1,000 requests, least squares over requests after `warm`) and VmHWM growth."""
    if len(rows) < 2 * warm:
        return None
    y = np.array([r["VmRSS"] for r in rows[warm:]])
    slope = float(np.polyfit(np.arange(len(y)), y, 1)[0]) * 1000
    hwm = [r["VmHWM"] for r in rows]
    return {"requests": len(rows), "rss_slope_mb_per_1k": round(slope, 4),
            "hwm_growth_50_to_200_mb": round(hwm[warm - 1] - hwm[49], 1),
            "hwm_growth_after_200_mb": round(hwm[-1] - hwm[warm - 1], 1)}


def bucket(k: int) -> str:
    return "2" if k == 2 else "3-5" if k <= 5 else "6-20" if k <= 20 else "21+"


def summarise(runs: dict) -> dict:
    out = {}
    for (rel, var), by_order in runs.items():
        peaks = {o: r["peak_hwm"] for o, r in by_order.items()}
        rows = [x for r in by_order.values() for x in r["rows"]]
        gain = {}
        for x in rows:  # the largest step in VmHWM a shape caused, over every order and pass
            key = f"{x['chars']}|{x['k']}|{x['desc']}"
            gain[key] = max(gain.get(key, 0.0), x["hwm_gain"])
        lat = {}
        for x in rows:
            lat.setdefault(bucket(x["k"]), []).append(x["ms"])
        cap = next(iter(by_order.values())).get("memcap")
        limit = (cap or {}).get("limit_mb") if (cap or {}).get("mode") == "dynamic" else None
        out[f"{rel}|{var}"] = {
            "memcap": cap, "cap_budget_mb": limit and round(limit * 400 / 512, 1),
            "within_cap_budget": None if not limit else max(peaks.values()) <= limit * 400 / 512,
            "after_load_mb": [r["after_load"]["VmRSS"] for r in by_order.values()],
            "peak_hwm_mb_by_order": peaks, "peak_hwm_mb": max(peaks.values()),
            "peak_spread_mb": round(max(peaks.values()) - min(peaks.values()), 1),
            "orders_over_budget": sum(v > BUDGET_MB for v in peaks.values()),
            "max_tokens": max(x["tokens"] for x in rows),
            "drift": {o: d for o, r in by_order.items() if (d := drift(r["rows"])) is not None},
            "max_hwm_gain_by_shape": dict(sorted(gain.items(), key=lambda kv: -kv[1])[:8]),
            "latency_ms_by_bucket": {b: {"n": len(v), "p50": round(float(np.percentile(v, 50)), 1),
                                         "p95": round(float(np.percentile(v, 95)), 1)}
                                     for b, v in sorted(lat.items())}}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--release", required=True, help="comma-separated release dirs")
    ap.add_argument("--pool", required=True)
    ap.add_argument("--orders", type=int, default=4)
    ap.add_argument("--passes", type=int, default=2)
    ap.add_argument("--variants", default="deployed,mmap64k")
    ap.add_argument("--max-positions", type=int, default=None, help="serve at this render max_positions")
    ap.add_argument("--drift", type=int, default=0, help="one order of N random shapes instead of --orders")
    ap.add_argument("--mem-limits", default="", help="MB, e.g. 512,1024: one variant per limit (MAYAZ_MEM_LIMIT_MB)")
    ap.add_argument("--curve", default="", help="memcurve.json to place beside each release (dynamic token cap)")
    ap.add_argument("--chars", default=",".join(map(str, CHARS)), help="state lengths of the synthetic shapes")
    ap.add_argument("--port", type=int, default=8791)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    pool, base, rng = texts(Path(a.pool)), shapes(tuple(map(int, a.chars.split(",")))), np.random.default_rng(0)
    variants = [v for v in a.variants.split(",") if v]
    for mb in filter(None, a.mem_limits.split(",")):
        VARIANTS[f"mem{mb}"] = {"MAYAZ_MEM_LIMIT_MB": mb}
        variants.append(f"mem{mb}")
    reqs = [request(s, pool, rng) for s in base]
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    runs = {}
    for rel in a.release.split(","):
        rel = Path(rel)
        name = rel.parent.name if rel.name.startswith("mayaz-") else rel.name
        if a.max_positions:
            rel = at_length(rel, a.max_positions, out.parent / "releases")
        if a.curve:
            rel = with_curve(rel, Path(a.curve), out.parent / "releases")
        cfg = json.loads((rel / "render.json").read_text()) if (rel / "render.json").exists() else {}
        for var in variants:
            plan = {"drift": drift_order(a.drift, len(base))} if a.drift else orders(a.orders, base)
            for oname, order in plan.items():
                log = out.parent / f"server_{name}_{var}_{oname}.log"
                r = run_one(rel, var, order, reqs, base, 1 if a.drift else a.passes, a.port, log)
                runs.setdefault((name, var), {})[oname] = r
                print(f"[replay] {name} {var} {oname}: after load {r['after_load']['VmRSS']} MB, "
                      f"peak VmHWM {r['peak_hwm']} MB, render {cfg}", flush=True)
    res = {"label": "server replay, synthetic shapes from the training pool (Fable C2/C11)", "setting": "C",
           "budget_mb": BUDGET_MB, "max_positions": a.max_positions, "drift_requests": a.drift,
           "shapes": len(base), "passes": a.passes,
           "variants": VARIANTS,
           "summary": summarise(runs),
           "runs": {f"{n}|{v}": {o: {k: r[k] for k in ("after_load", "peak_hwm", "rows")} for o, r in d.items()}
                    for (n, v), d in runs.items()}}
    out.write_text(json.dumps(res, indent=1))
    print(json.dumps(res["summary"], indent=1))


if __name__ == "__main__":
    main()
