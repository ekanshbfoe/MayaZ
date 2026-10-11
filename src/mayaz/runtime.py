"""ONNX Runtime session for the served model (numpy + onnxruntime only: the server imports this, never torch).

Inputs are the arrays `render.collate` builds; the graph returns raw logits [B, K] with -1e4 in padded slots.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import onnxruntime as ort

INPUT_NAMES = ("input_ids", "position_ids", "segment_ids", "q_mask", "opt_start", "opt_end", "opt_mask")


class Session:
    def __init__(self, path: str | Path, threads: int = 1):
        self.options = ort.SessionOptions()
        self.options.intra_op_num_threads = threads
        self.options.inter_op_num_threads = 1
        self.options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        self.options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.options.enable_cpu_mem_arena = False  # no arena growth across request shapes (512 MB box)
        self.sess = ort.InferenceSession(str(path), self.options, providers=["CPUExecutionProvider"])

    def logits(self, batch: dict[str, np.ndarray]) -> np.ndarray:
        return self.sess.run(["logits"], {k: batch[k] for k in INPUT_NAMES})[0]


def softmax(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    z = logits / temperature
    z = z - z.max(-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(-1, keepdims=True)
