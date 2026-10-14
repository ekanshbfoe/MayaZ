"""Inference: the training repo's own renderer, runtime and tournament (numpy + tokenizers + onnxruntime only).

Batch size 1, no padding. One lock around session.run: concurrent requests queue instead of multiplying memory.
"""
from __future__ import annotations

import json
import os
import threading
from pathlib import Path

import numpy as np

from mayaz.model.render import DEFAULT_RENDER, RenderConfig, TextEncoder, collate, render_item
from mayaz.model.tournament import tournament
from mayaz.runtime import Session, softmax, temperature_for
from mayaz.text import option_text

DIRECT_MAX = 64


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
        rj = Path(model_path).with_name("render.json")
        self.render = RenderConfig.from_dict(json.loads(rj.read_text())) if rj.exists() else DEFAULT_RENDER
        self.lock = threading.Lock()

    def _probs(self, item: dict) -> tuple[np.ndarray, int]:
        r = render_item(item, self.tok, self.render)
        with self.lock:
            z = self.session.logits(collate([r], self.tok.pad_id))[0]
        return softmax(z, temperature_for(self.temps, item["type"], len(z))), len(r.input_ids)

    def decide(self, qtype: str, state, question: str, options: list[tuple[str, str | None]]) -> dict:
        item = {"type": qtype, "state": state, "question": question,
                "options": [{"key": k, "text": option_text(qtype, k, d)} for k, d in options]}
        keys = [o["key"] for o in item["options"]]
        tokens = 0

        def score(sub: list[str]) -> np.ndarray:
            nonlocal tokens
            by = {o["key"]: o for o in item["options"]}
            p, n = self._probs({**item, "options": [by[k] for k in sub]})
            tokens += n
            return p

        p = tournament(keys, score, direct_max=DIRECT_MAX)
        i = int(np.argmax(p))
        return {"choice": keys[i], "probabilities": dict(zip(keys, p.tolist(), strict=True)),
                "confidence": float(p[i]), "tokens": tokens}
