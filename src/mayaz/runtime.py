"""ONNX Runtime session for the served model (numpy + onnxruntime only: the server imports this, never torch).

Inputs are the arrays `render.collate` builds; the graph returns raw logits [B, K] with -1e4 in padded slots.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import onnxruntime as ort

INPUT_NAMES = ("input_ids", "position_ids", "segment_ids", "q_mask", "opt_start", "opt_end", "opt_mask")


class Session:
    def __init__(self, path: str | Path, threads: int = 1, providers: list[str] | None = None):
        self.options = ort.SessionOptions()
        self.options.intra_op_num_threads = threads
        self.options.inter_op_num_threads = 1
        self.options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        self.options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.options.enable_cpu_mem_arena = False  # no arena growth across request shapes (512 MB box)
        # memory patterns over-reserve on dynamic shapes: peak 367-381 MB vs 341-343 MB at 1,536 tokens x 64 options
        # with identical latency (Phase 0.5 microbenchmark, runs/microbench_m1.json; Fable R3)
        self.options.enable_mem_pattern = False
        self.sess = ort.InferenceSession(str(path), self.options, providers=providers or ["CPUExecutionProvider"])
        self.provider = self.sess.get_providers()[0]  # the one actually used (CUDA may fall back to CPU)

    def logits(self, batch: dict[str, np.ndarray]) -> np.ndarray:
        return self.sess.run(["logits"], {k: batch[k] for k in INPUT_NAMES})[0]


def softmax(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    z = logits / temperature
    z = z - z.max(-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(-1, keepdims=True)


def bucket(k: int) -> str:
    """Cardinality bucket {2, 3-5, 6-20, 21+} (same as mayaz.eval.metrics.bucket_of)."""
    if k < 2:
        raise ValueError(f"need at least 2 options, got {k}")
    return "2" if k == 2 else "3-5" if k <= 5 else "6-20" if k <= 20 else "21+"


def temperature_for(temps: dict, qtype: str, k: int) -> float:
    b = bucket(k)
    return float(temps["by_key"].get(f"{qtype}|{b}", temps["by_bucket"].get(b, temps["global"])))
