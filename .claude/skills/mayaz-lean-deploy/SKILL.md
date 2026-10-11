---
name: mayaz-lean-deploy
description: Scaffold, harden, and deploy the MayaZ inference API, a minimal FastAPI + ONNX Runtime server that must fit Render's free tier (512 MB RAM, 0.1 vCPU) with no PyTorch or transformers. Use when creating or changing the server, its requirements, Dockerfile or render.yaml, or when debugging memory, OOM, cold-start or latency problems in deployment.
---

# MayaZ lean deployment (Render free tier: 512 MB, 0.1 vCPU)

The inputs come from the `mayaz-onnx-int8-export` skill: `mayaz_int8.onnx`, `tokenizer.json` and `temperatures.json`, plus the pinned onnxruntime version listed in `EXPORT_REPORT.md`.

## Hard rules

1. **No `torch`, `transformers`, `optimum`, `sentence-transformers`, `accelerate` or `scipy`**, not even as a transitive dependency. Tokenise with the Rust `tokenizers` package and compute softmax with numpy.
2. **One process, one model session.** `--workers 1`, no gunicorn pre-fork. Each extra worker loads its own copy of the model and memory doubles.
3. **One inference thread.** At 0.1 vCPU, extra threads only get throttled.
4. Use **the same `onnxruntime` version** the export was verified with. Pin every dependency with `==`.
5. Memory budget: **peak RSS ≤ 400 MB** measured under `--cpus=0.1 -m 512m`. That leaves headroom for Render's own overhead and request spikes.

## Layout

```
server/
  app/main.py          # FastAPI app, lifespan loads the model once
  app/inference.py     # tokenisation + sequence building + session.run + softmax
  app/schemas.py       # pydantic request/response models with hard limits
  tests/test_parity.py # server outputs == reference outputs from export step
  requirements.txt
  Dockerfile
  render.yaml
  scripts/fetch_model.sh
```

## requirements.txt (pin exact versions)

```
fastapi==<ver>
uvicorn==<ver>          # plain, not [standard]
onnxruntime==<SAME AS EXPORT>
tokenizers==<ver>
numpy==<ver>
```

After `pip install -r requirements.txt`, CI runs this check and fails if any banned package is installed:
`pip list --format=freeze | grep -Ei '^(torch|transformers|optimum|sentence-transformers|accelerate|scipy)=' && exit 1 || true`

## ONNX Runtime session

```python
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")   # must be set before importing onnxruntime
import onnxruntime as ort

so = ort.SessionOptions()
so.intra_op_num_threads = 1
so.inter_op_num_threads = 1
so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
so.enable_cpu_mem_arena = False     # the arena keeps growing across dynamic shapes; we want flat RSS
so.enable_mem_pattern = False       # memory patterns don't help with dynamic sequence lengths
so.add_session_config_entry("session.intra_op.allow_spinning", "0")  # no busy-wait burning the CPU quota
session = ort.InferenceSession(MODEL_PATH, sess_options=so, providers=["CPUExecutionProvider"])
```

Benchmark with the arena on and off. Keep it off unless turning it on is measurably faster **and** stays inside the memory budget.

## App structure

- **Load the model in the `lifespan` handler**, never per request and never at import time inside a request path. Keep the session, tokenizer and temperatures in `app.state`.
- **Batch size 1, no padding.** Tokenise to the item's real length, truncating to `max_len` with the same truncation as training.
- **Pre- and post-processing must match training byte for byte**: sequence rendering, option markers, shared position ids for options, boundary pointer indices, the −1e4 mask value, and the temperature lookup by cardinality bucket {2, 3–5, 6–20, 21+}. Copy this code from the training repo into `inference.py` and test it; don't rewrite it.
- Inference endpoints are plain `def` (FastAPI runs them in its threadpool) and guarded by a `threading.Lock`, so only one `session.run` executes at a time. Requests that arrive concurrently queue up rather than multiplying memory use.
- **Validate input before tokenising**: a maximum `state` length (characters), 2–64 options, a maximum length per option description, unique option keys, and a known `type`. Reject anything else with 422.
- Responses contain `choice`, `probabilities` (per key), `confidence` (max p) and `abstain` (`confidence < min_confidence`, configurable through an environment variable).
- `GET /healthz` returns `{"ok": true}` without running inference (Render pings it). `GET /readyz` runs one tiny cached inference.
- Logging: one line per request with latency, option count and token count. Never log the request text.

## Dockerfile

```dockerfile
FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 MALLOC_ARENA_MAX=2
WORKDIR /srv
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY app ./app
COPY artifacts ./artifacts
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000} --workers 1 --no-access-log"]
```

`MALLOC_ARENA_MAX=2` stops glibc from creating a separate memory arena per thread, which reduces RSS creep.

## Shipping the model file

Render's free tier has no persistent disk, and keeping a 50–150 MB binary in plain git is fragile. Host `mayaz_int8.onnx` on the Hugging Face Hub (private, read token), a GitHub Release, or Kaggle Models. `scripts/fetch_model.sh` downloads it **at build time** with `curl` and checks a **sha256** against a pinned value. A failed checksum fails the build.

## render.yaml (Blueprint)

```yaml
services:
  - type: web
    name: mayaz-api
    runtime: docker
    plan: free
    healthCheckPath: /healthz
    envVars:
      - key: MAYAZ_MIN_CONFIDENCE
        value: "0.5"
      - key: HF_TOKEN
        sync: false        # set in dashboard, never commit
```

Cold starts: Render's free tier spins the service down after 15 minutes without traffic, and spinning back up takes about a minute. Model load time adds to that. Keep load time small (no warm-up loops) and record it in the logs. Don't add keep-alive pinging unless the user asks for it.

## Pre-deploy gate (run locally, must pass)

```bash
docker build -t mayaz-api server/
docker run --rm --cpus=0.1 -m 512m -p 8000:8000 mayaz-api
```

Then measure:
- `tests/test_parity.py`: probabilities from the server match the export step's INT8 reference outputs within 1e-5 for 100 items.
- Peak RSS ≤ 400 MB (`docker stats`, or `VmHWM` read through a debug-only endpoint that is disabled in production), after load and after 200 sequential requests. Watch for growth between request 50 and request 200: a rise there is a leak or arena creep.
- p50 and p95 latency on real items, reported by cardinality bucket (2, 3–5, 6–20, 21+).
- Banned-package check passes.
- Image size reported.

Write the numbers to `server/DEPLOY_REPORT.md`. Only then deploy, and only after the user confirms. Deploying is an outward-facing action.
