# Deploy report: the MayaZ family on Render-free limits (0.1 vCPU, 512 MB)

One Render service serves exactly one tier, chosen by `MAYAZ_MODEL` (`mayaz-17m` | `mayaz-32m` | `mayaz-68m`,
default `mayaz-32m`). The tier names resolve through `server/app/models.json` to a release asset (sha256-pinned,
fetched at build time by `server/scripts/fetch_model.sh`) and a temperatures file.

Method (`scripts/bench_server.py`): the real server (`uvicorn app.main:app --workers 1`, one ONNX Runtime thread,
CPU arena off) in a systemd user scope with `MemoryMax=512M MemorySwapMax=0 CPUQuota=10%`, the cgroup equivalent
of `docker run --cpus=0.1 -m 512m` (Docker is not installed on the build machine). Requests are bucket-stratified
calib-holdout items sent one at a time (200 for every row below). Raw results: `doc/runs/v1_bench_*.json`,
`doc/runs/family_68m_bench_embed8.json`, `runs/bench17_*.json`.

## Verdict per tier

| tier | served file | size | p50 / p95 | peak RSS | RSS 50 → 200 | startup | verdict |
|---|---|---|---|---|---|---|---|
| **mayaz-17m** | fp32 | 67.6 MB | **0.60 s / 2.20 s** | **242 MB** | +1.5 MB | 12.4 s | **fits** |
| **mayaz-32m** (default) | fp32 | 129.5 MB | 1.50 s / 5.31 s | 353 MB | −1 MB | 13.4 s | **fits** |
| **mayaz-68m** | INT8 + embed8 | 78.2 MB | 6.35 s / 17.7 s | 367 MB | +12 MB | 16.4 s | **fits-but-slow** |

Rules: fits = peak RSS < 400 MB, no meaningful growth from request 50 to 200, parity exact; fits-but-slow = fits
with p95 > 10 s. Parity (max |Δp| vs the in-process reference, 100 items) is 0.0 for every row.

Accuracy (held-out, once per tier; `doc/EVAL_REPORT_v1.md`, `doc/EVAL_REPORT_17m.md`, `doc/EVAL_REPORT_68m.md`):

| tier | internal test | typed_decisions | non-subjective eval sets |
|---|---|---|---|
| 17M | .781 | .740 | .728 |
| 32M | .782 | .732 | .737 |
| 68M | .813 | .764 | .809 |

p95 at 10% CPU is dominated by CFS quota throttling (a request waits for the next 100 ms period). 68M's latency is
CPU-bound: it is the tier for a paid instance (1 vCPU cuts it roughly tenfold) or for the browser package.

## Per-bucket latency (p50 / p95, seconds)

| tier | 2 options | 3–5 | 6–20 | 21+ |
|---|---|---|---|---|
| 17M fp32 | 0.40 / 2.07 | 0.40 / 2.35 | 0.51 / 1.51 | 1.35 / 2.20 |
| 32M fp32 | 1.00 / 5.13 | 0.95 / 5.81 | 1.25 / 3.63 | 3.20 / 5.20 |
| 68M INT8 + embed8 | 4.95 / 16.98 | 4.50 / 19.17 | 5.65 / 12.73 | 11.40 / 16.88 |

Variants measured but not served: 32M INT8 (p50 2.25 s, peak 304 MB: slower than fp32 at one thread); 68M INT8
with fp32 embeddings (151.8 MB, peak 429 MB: over budget); 17M INT8 + embed8 (18.7 MB, p50 0.80 s, peak 176 MB:
slower than fp32, kept for the browser).

## Checks

- Server tests (`tests/server`, 21): parity with the reference pipeline within 1e-5; 422 on every limit (options
  2–256, unique keys, state ≤ 20,000 chars, question ≤ 1,000, key ≤ 80, description ≤ 500, reserved tokens, type);
  tournament above 64 options; JSON state; tier resolution (name, raw path, unknown tier fails with the choices);
  `model` in every response and `GET /model`; RSS over `MAYAZ_RSS_BUDGET_MB` turns `/readyz` to not-ready with the
  reason; **no torch / transformers / optimum / sentence-transformers / accelerate / scipy imported**. The
  Dockerfile repeats the banned-package check after install.
- Requirements pinned (`server/requirements.txt`): fastapi 0.141.1, uvicorn 0.52.4, onnxruntime 1.23.2 (= export),
  tokenizers 0.23.3, numpy 2.5.4.
- Model fetch at build time, tested for every tier against the real private releases (`v1-onnx` for 32M,
  `family-v1` for 17M and 68M): download, sha256 match; an unknown tier and a tier without an asset both fail the
  build with a clear message.

## Deploying (1-click)

Render dashboard → New → Blueprint → this repository (`server/render.yaml`). Set `MAYAZ_MODEL` (default
`mayaz-32m`) and, while the release is private, `MAYAZ_MODEL_TOKEN` (a read-only GitHub token). To switch tiers,
edit `MAYAZ_MODEL` and redeploy; the build fetches that tier's model.

## Not yet done

- Docker image size and an in-Docker run (Docker not installed locally; the cgroup run covers memory and CPU).
- Live Render deploy (M4.6): needs the user's Render account.
