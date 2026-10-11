"""MayaZ decision API: FastAPI + ONNX Runtime, one worker, one inference thread, no torch.

Config (environment): MAYAZ_MODEL, MAYAZ_TOKENIZER, MAYAZ_TEMPERATURES (paths; default artifacts/ next to app/),
MAYAZ_MIN_CONFIDENCE (abstain below this max probability, default 0.5).
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")  # before onnxruntime is imported

import logging  # noqa: E402
import time  # noqa: E402
from contextlib import asynccontextmanager  # noqa: E402
from pathlib import Path  # noqa: E402

from fastapi import FastAPI, Request  # noqa: E402

from app.inference import Model  # noqa: E402
from app.schemas import DecideRequest, DecideResponse  # noqa: E402

ART = Path(__file__).resolve().parents[1] / "artifacts"
log = logging.getLogger("mayaz")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")


def _rss_mb() -> float:
    try:
        for line in open("/proc/self/status"):
            if line.startswith("VmRSS"):
                return int(line.split()[1]) / 1024
    except OSError:
        pass
    return -1.0


@asynccontextmanager
async def lifespan(app: FastAPI):
    t0 = time.time()
    app.state.model = Model(os.environ.get("MAYAZ_MODEL", ART / "mayaz_int8.onnx"),
                            os.environ.get("MAYAZ_TOKENIZER", ART / "tokenizer.json"),
                            os.environ.get("MAYAZ_TEMPERATURES", ART / "temperatures.json"))
    app.state.min_conf = float(os.environ.get("MAYAZ_MIN_CONFIDENCE", "0.5"))
    log.info("model loaded in %.2f s, rss %.0f MB", time.time() - t0, _rss_mb())
    yield


app = FastAPI(title="MayaZ", version="1", lifespan=lifespan)
READY_PROBE = ("choice", "The card was charged twice.", "Which intent?", [("refund", None), ("greeting", None)])


@app.get("/healthz")
def healthz() -> dict:
    return {"ok": True}


@app.get("/readyz")
def readyz(request: Request) -> dict:
    r = request.app.state.model.decide(*READY_PROBE)
    return {"ok": abs(sum(r["probabilities"].values()) - 1) < 1e-4}


@app.post("/decide", response_model=DecideResponse)
def decide(req: DecideRequest, request: Request) -> DecideResponse:
    t0 = time.time()
    r = request.app.state.model.decide(req.type, req.state, req.question,
                                       [(o.key, o.description) for o in req.options])
    log.info("decide k=%d tokens=%d ms=%.0f rss=%.0f", len(req.options), r["tokens"], 1000 * (time.time() - t0),
             _rss_mb())  # never the request text
    return DecideResponse(choice=r["choice"], probabilities=r["probabilities"], confidence=r["confidence"],
                          abstain=r["confidence"] < request.app.state.min_conf)
