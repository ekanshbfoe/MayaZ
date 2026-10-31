"""Inference: the training repo's own renderer, runtime and tournament (numpy + tokenizers + onnxruntime only).

Batch size 1, no padding. One lock around session.run: concurrent requests queue instead of multiplying memory.
"""
from __future__ import annotations

import dataclasses
import json
import os
import threading
from pathlib import Path

import numpy as np

from app import memcap
from mayaz.model.render import DEFAULT_RENDER, RenderConfig, TextEncoder, collate, render_item
from mayaz.model.tournament import tournament
from mayaz.runtime import Session, softmax, temperature_for
from mayaz.text import option_text

DIRECT_MAX = 64
# engineer decision 2026-10-31: V2 releases (they ship render.json) serve the state over 1,536 positions (L_quality,
# 32M length probe: needle +.118, nothing regresses) under ONNX Runtime arena policy P1 (peak 304-315 MB, no drift);
# MAYAZ_MAX_POSITIONS overrides. V1 artifacts keep the 512 they were measured at.
SERVE_MAX_POSITIONS = 1536
# The dynamic cap (configure_cap, app/memcap.py) serves V2 releases at up to this many positions: the longest the 32M
# length probe validated (Gate 1 needle .673 at 4,096 vs .626 at 1,536, nothing regresses; 2026-10-31). V1 keeps 512.
QUALITY_MAX_POSITIONS = 4096
V1_MAX_POSITIONS = 512


class DoesNotFit(Exception):
    """The options and question alone exceed the token cap (served as 413 with the cap, never the request text)."""


def execution_providers() -> list[str]:
    """MAYAZ_EP=cuda runs on a GPU (onnxruntime-gpu, evaluation only); the default and the deployment are CPU."""
    if os.environ.get("MAYAZ_EP", "cpu").lower() == "cuda":
        return ["CUDAExecutionProvider", "CPUExecutionProvider"]
    return ["CPUExecutionProvider"]


class Model:
    def __init__(self, model_path: str | Path, tokenizer_path: str | Path, temperatures_path: str | Path):
        self.session = Session(model_path, threads=1, providers=execution_providers())
        self.tok = TextEncoder(tokenizer_path)
        self.temps = json.loads(Path(temperatures_path).read_text())
        # V2: a release may carry render.json (e.g. head-and-tail truncation) next to the model; V1 has none
        self.model_path = Path(model_path)
        rj = self.model_path.with_name("render.json")
        self.v2 = rj.exists()
        self.release_render = RenderConfig.from_dict(json.loads(rj.read_text())) if self.v2 else DEFAULT_RENDER
        self.lock = threading.Lock()
        self._static(os.environ, "not configured")

    def _static(self, env, reason: str) -> None:
        """The fixed lengths (no memory curve for this graph, or MAYAZ_MEMCAP=off): V2 1,536 positions
        (MAYAZ_MAX_POSITIONS overrides), V1 the 512 it was measured at; max_tokens as shipped, widened to positions +
        the option room above it."""
        L = int(env.get("MAYAZ_MAX_POSITIONS", SERVE_MAX_POSITIONS)) if self.v2 else self.release_render.max_positions
        T = self.release_render.max_tokens
        T = T if L <= T else L + memcap.OPTION_ROOM  # the probe's render family above the shipped total
        self.render = dataclasses.replace(self.release_render, max_positions=L, max_tokens=T)
        self.cap = {"mode": "static", "reason": reason, "max_positions": L, "max_tokens": self.render.max_tokens}

    def configure_cap(self, env=None, root: str = "/", rss_mb: float | None = None) -> dict:
        """Phase 0.6 (engineer decision 2026-10-31): size the token ceiling to this box's memory. The limit comes
        from memcap.detect_limit, the overhead is this server's RSS after a warm-up minus the curve's bare-process
        load, and the lengths come from memcap.plan over the graph's measured envelope (memcurve.json next to the
        model, or MAYAZ_MEM_CURVE). Without a matching curve, or with MAYAZ_MEMCAP=off, the lengths stay static."""
        env = os.environ if env is None else env
        if env.get("MAYAZ_MEMCAP", "on").lower() == "off":
            self._static(env, "MAYAZ_MEMCAP=off")
            return self.cap
        path = Path(env.get("MAYAZ_MEM_CURVE") or self.model_path.with_name("memcurve.json"))
        envelope, why = memcap.load_curve(path, self.model_path, self.session.allocator)
        if envelope is None:
            self._static(env, why)
            return self.cap
        if rss_mb is None:
            self.decide("choice", "warm-up " * 100, "Which?", [("a", None), ("b", None)])  # ~128 tokens
            rss_mb = memcap.vm_status(root).get("VmRSS", 0.0)
        overhead = max(0.0, rss_mb - float(json.loads(path.read_text())["rss_ref_mb"])) * 2**20
        source, limit = memcap.detect_limit(root, env)
        l_quality = int(env.get("MAYAZ_MAX_POSITIONS", QUALITY_MAX_POSITIONS)) if self.v2 else V1_MAX_POSITIONS
        self._apply({"mode": "dynamic", **memcap.plan(limit, source, overhead, envelope, l_quality,
                                                         envelope.l_hard)})
        return self.cap

    def _apply(self, cap: dict) -> None:
        self.cap = cap
        self.render = dataclasses.replace(self.release_render, max_positions=cap["max_positions"],
                                          max_tokens=cap["max_tokens"])

    def watch(self, hwm_before_mb: float, hwm_after_mb: float) -> None:
        """Watchdog: if a request raised the peak past the budget share of the limit, shrink the cap (never loosen)."""
        if self.cap["mode"] != "dynamic" or hwm_after_mb <= hwm_before_mb:
            return
        if hwm_after_mb > memcap.FRAC * self.cap["limit_mb"]:
            self._apply(memcap.tightened(self.cap, self.cap["l_quality"]))

    def render_for(self, k: int) -> RenderConfig:
        """K > DIRECT_MAX runs the tournament (several passes over the state): plain head truncation at 512
        positions, no select-then-read, so a wide list over a long state stays within the latency budget
        (engineer decision 2026-10-15)."""
        if k <= DIRECT_MAX:
            return self.render
        return dataclasses.replace(self.render, select=False, max_positions=min(512, self.render.max_positions))

    def _probs(self, item: dict, cfg: RenderConfig | None = None) -> tuple[np.ndarray, int]:
        try:
            r = render_item(item, self.tok, cfg or self.render)
        except ValueError as e:  # render_item: the options and question alone exceed max_tokens / max_positions
            raise DoesNotFit(str(e).split(":")[0]) from None
        with self.lock:
            z = self.session.logits(collate([r], self.tok.pad_id))[0]
        return softmax(z, temperature_for(self.temps, item["type"], len(z))), len(r.input_ids)

    def decide(self, qtype: str, state, question: str, options: list[tuple[str, str | None]]) -> dict:
        item = {"type": qtype, "state": state, "question": question,
                "options": [{"key": k, "text": option_text(qtype, k, d)} for k, d in options]}
        keys = [o["key"] for o in item["options"]]
        cfg = self.render_for(len(keys))
        tokens = 0

        def score(sub: list[str]) -> np.ndarray:
            nonlocal tokens
            by = {o["key"]: o for o in item["options"]}
            p, n = self._probs({**item, "options": [by[k] for k in sub]}, cfg)
            tokens += n
            return p

        p = tournament(keys, score, direct_max=DIRECT_MAX)
        i = int(np.argmax(p))
        return {"choice": keys[i], "probabilities": dict(zip(keys, p.tolist(), strict=True)),
                "confidence": float(p[i]), "tokens": tokens}
