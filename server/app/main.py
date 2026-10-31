"""MayaZ decision API: FastAPI + ONNX Runtime, one worker, one inference thread, no torch.

Config (environment): MAYAZ_MODEL (a tier from app/models.json: mayaz-17m | mayaz-32m | mayaz-68m, default
mayaz-32m; or a raw .onnx path), MAYAZ_TOKENIZER, MAYAZ_TEMPERATURES (paths; default artifacts/ next to app/, the
tier's temperatures file), MAYAZ_MIN_CONFIDENCE (abstain below this max probability, default 0.5),
MAYAZ_RSS_BUDGET_MB (default 400: above it after loading, /readyz reports not ready with the reason),
MAYAZ_ORT_ALLOCATOR (p1 by default; off = no arena), MAYAZ_MAX_POSITIONS (V2 positions: the static length, default
1,536, or the dynamic cap's quality bound, default 4,096), MAYAZ_MEMCAP (on by default: the token ceiling follows the
detected memory limit through the graph's memcurve.json, app/memcap.py; off = static), MAYAZ_MEM_LIMIT_MB (overrides
the detected limit), MAYAZ_MEM_CURVE (curve path; default next to the model).
One process serves exactly one tier.
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")  # before onnxruntime is imported
# ONNX Runtime arena policy P1 (32M roadmap 0.4, engineer decision 2026-10-31): the 400 MB server default
os.environ.setdefault("MAYAZ_ORT_ALLOCATOR", "p1")

import logging  # noqa: E402
import time  # noqa: E402
from contextlib import asynccontextmanager  # noqa: E402
from pathlib import Path  # noqa: E402

from fastapi import FastAPI, Request  # noqa: E402
from fastapi.responses import JSONResponse  # noqa: E402

from app.inference import DoesNotFit, Model  # noqa: E402
from app.schemas import DecideRequest, DecideResponse  # noqa: E402
from app.systemone import SystemOneRequest, answer  # noqa: E402
from app.tiers import default_tier, resolve  # noqa: E402

ART = Path(__file__).resolve().parents[1] / "artifacts"
log = logging.getLogger("mayaz")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")


def _mem_mb(field: str = "VmRSS") -> float:
    try:
        for line in open("/proc/self/status"):
            if line.startswith(field):
                return int(line.split()[1]) / 1024
    except OSError:
        pass
    return -1.0


def _rss_mb() -> float:
    return _mem_mb("VmRSS")


@asynccontextmanager
async def lifespan(app: FastAPI):
    t0 = time.time()
    tier = resolve(os.environ.get("MAYAZ_MODEL") or default_tier(), ART)
    app.state.tier = tier
    app.state.model = Model(tier["model"], os.environ.get("MAYAZ_TOKENIZER", ART / "tokenizer.json"),
                            os.environ.get("MAYAZ_TEMPERATURES", tier["temperatures"]))
    app.state.min_conf = float(os.environ.get("MAYAZ_MIN_CONFIDENCE", "0.5"))
    rss, budget = _rss_mb(), float(os.environ.get("MAYAZ_RSS_BUDGET_MB", "400"))
    app.state.not_ready = f"rss {rss:.0f} MB after loading exceeds budget {budget:.0f} MB" if rss > budget else None
    cap = app.state.model.configure_cap()  # Phase 0.6: the token ceiling for this box's memory
    if cap["max_tokens"] < MIN_TOKENS and not app.state.not_ready:
        app.state.not_ready = f"token cap {cap['max_tokens']} below {MIN_TOKENS}: not enough memory for the model"
    log.info("token cap %s", {k: v for k, v in cap.items()})
    log.info("%s loaded in %.2f s, rss %.0f MB%s", tier["tier"], time.time() - t0, rss,
             f" (NOT READY: {app.state.not_ready})" if app.state.not_ready else "")
    yield


MIN_TOKENS = 512  # below this the cap cannot hold a typical request


app = FastAPI(title="MayaZ", version="1", lifespan=lifespan)


@app.middleware("http")
async def cap_headers(request: Request, call_next):
    """Audit (Phase 0.6): every response names the token ceiling this server runs at."""
    response = await call_next(request)
    model = getattr(request.app.state, "model", None)
    if model is not None:
        response.headers["X-MayaZ-Token-Cap"] = str(model.render.max_tokens)
        response.headers["X-MayaZ-Max-Positions"] = str(model.render.max_positions)
        response.headers["X-MayaZ-Cap-Mode"] = str(model.cap["mode"])
    return response


@app.exception_handler(DoesNotFit)
def does_not_fit(request: Request, exc: DoesNotFit) -> JSONResponse:
    """413 with the cap and where the limit came from; never the request text."""
    model = request.app.state.model
    return JSONResponse(status_code=413, content={
        "error": "the options and question alone exceed the token cap", "token_cap": model.render.max_tokens,
        "max_positions": model.render.max_positions, "limit_source": model.cap.get("limit_source", "static")})
READY_PROBE = ("choice", "The card was charged twice.", "Which intent?", [("refund", None), ("greeting", None)])


@app.get("/healthz")
def healthz() -> dict:
    return {"ok": True}


@app.get("/readyz")
def readyz(request: Request) -> dict:
    if request.app.state.not_ready:
        return {"ok": False, "reason": request.app.state.not_ready}
    r = request.app.state.model.decide(*READY_PROBE)
    return {"ok": abs(sum(r["probabilities"].values()) - 1) < 1e-4}


@app.get("/model")
def model_info(request: Request) -> dict:
    t = request.app.state.tier
    return {"model": t["tier"], **{k: v for k, v in t["meta"].items() if k not in ("asset_url", "sha256")},
            "memcap": request.app.state.model.cap}


@app.post("/decide", response_model=DecideResponse)
def decide(req: DecideRequest, request: Request) -> DecideResponse:
    t0, hwm = time.time(), _mem_mb("VmHWM")
    r = request.app.state.model.decide(req.type, req.state, req.question,
                                       [(o.key, o.description) for o in req.options])
    request.app.state.model.watch(hwm, _mem_mb("VmHWM"))
    log.info("decide k=%d tokens=%d ms=%.0f rss=%.0f", len(req.options), r["tokens"], 1000 * (time.time() - t0),
             _rss_mb())  # never the request text
    return DecideResponse(model=request.app.state.tier["tier"], choice=r["choice"],
                          probabilities=r["probabilities"], confidence=r["confidence"],
                          abstain=r["confidence"] < request.app.state.min_conf)


@app.post("/v1/systemone")
def systemone(req: SystemOneRequest, request: Request) -> dict:
    """TypeSafe-compatible endpoint (see app/systemone.py): each question is one /decide call on the shared state."""
    t0, hwm = time.time(), _mem_mb("VmHWM")
    model, answers, tokens = request.app.state.model, {}, 0
    for qid, q in req.questions.items():
        r = model.decide(q.type, req.state, q.instructions, q.options())
        tokens += r["tokens"]
        answers[qid] = answer(q, r)
    model.watch(hwm, _mem_mb("VmHWM"))
    ms = 1000 * (time.time() - t0)
    log.info("systemone q=%d tokens=%d ms=%.0f rss=%.0f", len(answers), tokens, ms, _rss_mb())
    return {"model": request.app.state.tier["tier"], "answers": answers,
            "usage": {"input_tokens": tokens, "output_tokens": 0},
            "runtime": {"server_ms": round(ms, 1), "rss_mb": round(_rss_mb(), 1), "hwm_mb": round(_mem_mb("VmHWM"), 1),
                        "ep": model.session.provider}}
