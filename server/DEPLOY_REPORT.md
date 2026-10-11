# Deploy report (M4.3, M4.5): v1 server under Render-free limits

`scripts/bench_server.py`: the real server (`uvicorn app.main:app --workers 1`, one ONNX Runtime thread, CPU arena
off) in a systemd user scope with `MemoryMax=512M MemorySwapMax=0 CPUQuota=10%`, the cgroup equivalent of
`docker run --cpus=0.1 -m 512m` (Docker is not installed on the build machine). 200 sequential requests: bucket-
stratified calib-holdout items converted to API requests. Raw results: `doc/runs/v1_bench_{fp32,int8}.json`.

| | **fp32 (shipped)** | INT8 |
|---|---|---|
| Model file | 129.5 MB | 91.7 MB |
| Startup (process start → /healthz) | 13.4 s | 13.4 s |
| RSS after load / after 50 / after 200 | 251 / 276 / 275 MB | 208 / 233 / 222 MB |
| Peak RSS (VmHWM) | **353 MB** (≤ 400) | 304 MB |
| RSS growth request 50 → 200 | −1 MB (no leak) | −10 MB |
| Latency p50 / p95, all | **1.50 s / 5.31 s** | 2.25 s / 6.30 s |
| p50 / p95, 2 options | 1.00 / 5.13 s | 1.70 / 5.99 s |
| p50 / p95, 3–5 | 0.95 / 5.81 s | 1.55 / 6.41 s |
| p50 / p95, 6–20 | 1.25 / 3.63 s | 1.95 / 4.43 s |
| p50 / p95, 21+ | 3.20 / 5.20 s | 4.00 / 6.24 s |
| Parity vs in-process reference (100 items) | max \|Δp\| 0.0 | 0.0 |
| Accuracy vs gold (these 200) | 0.740 | 0.745 |

p95 is dominated by CFS quota throttling at 10% CPU (a request waits for the next 100 ms period), not by item size.

## Checks

- Server tests (`tests/server`, 15): parity with the reference pipeline within 1e-5, 422 on every limit (options
  2–256, unique keys, state ≤ 20,000 chars, question ≤ 1,000, key ≤ 80, description ≤ 500, reserved tokens, type),
  tournament above 64 options, JSON state, and **no torch / transformers / optimum / sentence-transformers /
  accelerate / scipy imported** (subprocess check). The Dockerfile repeats the banned-package check after install.
- Requirements pinned (`server/requirements.txt`): fastapi 0.141.1, uvicorn 0.52.4, onnxruntime 1.23.2 (= export),
  tokenizers 0.23.3, numpy 2.5.4.
- Model fetch at build time: `server/scripts/fetch_model.sh` downloads the release asset and fails the build on a
  sha256 mismatch (tested both ways against the real private release).

## Not yet measured

- Docker image size and an in-Docker run (Docker not installed locally; the cgroup run covers memory and CPU).
- Live Render deploy (M4.6): needs a Render account connection, `MAYAZ_MODEL_URL` =
  `https://api.github.com/repos/ekanshbfoe/MayaZ/releases/assets/631504829` and a read-only GitHub token as
  `MAYAZ_MODEL_TOKEN` set in the Render dashboard.
