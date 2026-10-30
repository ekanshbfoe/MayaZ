"""ONNX Runtime session for the served model (numpy + onnxruntime only: the server imports this, never torch).

Inputs are the arrays `render.collate` builds; the graph returns raw logits [B, K] with -1e4 in padded slots.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import onnxruntime as ort

INPUT_NAMES = ("input_ids", "position_ids", "segment_ids", "q_mask", "opt_start", "opt_end", "opt_mask")
# Allocator policy (32M roadmap 0.4), per process from MAYAZ_ORT_ALLOCATOR: "off" (deployed: no arena, plain malloc)
# or "p1" (arena on, extend kSameAsRequested, shrunk after every run, initializers outside the arena)
ALLOCATORS = ("off", "p1")
_ENV_ARENA = []  # the process-wide CPU arena P1 registers once


def _register_p1_arena() -> None:
    if not _ENV_ARENA:
        info = ort.OrtMemoryInfo("Cpu", ort.OrtAllocatorType.ORT_ARENA_ALLOCATOR, 0, ort.OrtMemType.DEFAULT)
        ort.create_and_register_allocator(info, ort.OrtArenaCfg({"arena_extend_strategy": 1}))  # kSameAsRequested
        _ENV_ARENA.append(info)


class Session:
    def __init__(self, path: str | Path, threads: int = 1, providers: list[str] | None = None):
        self.allocator = os.environ.get("MAYAZ_ORT_ALLOCATOR", "off")
        if self.allocator not in ALLOCATORS:
            raise ValueError(f"MAYAZ_ORT_ALLOCATOR must be one of {ALLOCATORS}, got {self.allocator!r}")
        self.options = ort.SessionOptions()
        self.options.intra_op_num_threads = threads
        self.options.inter_op_num_threads = 1
        self.options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        self.options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.options.enable_cpu_mem_arena = False  # no arena growth across request shapes (512 MB box)
        # memory patterns over-reserve on dynamic shapes: peak 367-381 MB vs 341-343 MB at 1,536 tokens x 64 options
        # with identical latency (Phase 0.5 microbenchmark, runs/microbench_m1.json; Fable R3)
        self.options.enable_mem_pattern = False
        self.run_options = ort.RunOptions()
        if self.allocator == "p1":
            _register_p1_arena()
            self.options.enable_cpu_mem_arena = True
            self.options.add_session_config_entry("session.use_env_allocators", "1")
            self.options.add_session_config_entry("session.use_device_allocator_for_initializers", "1")
            self.run_options.add_run_config_entry("memory.enable_memory_arena_shrinkage", "cpu:0")
        self.sess = ort.InferenceSession(str(path), self.options, providers=providers or ["CPUExecutionProvider"])
        self.provider = self.sess.get_providers()[0]  # the one actually used (CUDA may fall back to CPU)

    def logits(self, batch: dict[str, np.ndarray]) -> np.ndarray:
        return self.sess.run(["logits"], {k: batch[k] for k in INPUT_NAMES}, self.run_options)[0]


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
