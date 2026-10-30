"""M4.1 / M4.2: export MayaZ to ONNX (opset 17, TorchScript exporter) and quantize weights only to INT8.

The graph is exactly what the server runs: structural masks are built inside it from segment and position ids,
and its output is raw logits (temperature and softmax stay in the server, so recalibration needs no re-export).
Weight-only MatMulNBits (bits 8, symmetric, accuracy_level 1): activations stay fp32, because ModernBERT-style
activation outliers break activation quantization. The head's projections stay fp32 (tiny, and they set the
final scores); the bilinear scorer is an Einsum, which the quantizer does not touch.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import onnx
import torch
from onnxruntime.quantization import matmul_nbits_quantizer as mnb

from mayaz.model.render import TextEncoder, collate, render_item
from mayaz.runtime import INPUT_NAMES

OPSET = 17
HEAD_PREFIXES = ("/proj_v/", "/proj_q/")
DYNAMIC = {"input_ids": {0: "b", 1: "seq"}, "position_ids": {0: "b", 1: "seq"}, "segment_ids": {0: "b", 1: "seq"},
           "q_mask": {0: "b", 1: "seq"}, "opt_start": {0: "b", 1: "k"}, "opt_end": {0: "b", 1: "k"},
           "opt_mask": {0: "b", 1: "k"}, "logits": {0: "b", 1: "k"}}


def export_onnx(model, path: str | Path, sample_item: dict, chunk: tuple[int, int] | None = None) -> None:
    """sample_item: a real item with >= 3 options, so no shape is traced as a constant.
    chunk = (q_chunk, l_max): export the chunked-attention graph (32M roadmap Phase 0.1) instead of dense masks."""
    if len(sample_item["options"]) < 3:
        raise ValueError("trace with at least 3 options")
    model = model.eval().float()
    b = collate([render_item(sample_item, TextEncoder())])
    args = tuple(torch.from_numpy(b[k]) for k in INPUT_NAMES)
    before, model.attn_chunk = getattr(model, "attn_chunk", None), chunk
    try:
        with torch.no_grad():
            torch.onnx.export(model, args, str(path), opset_version=OPSET, dynamo=False,
                              input_names=list(INPUT_NAMES), output_names=["logits"], dynamic_axes=DYNAMIC,
                              do_constant_folding=True, external_data=False)
    finally:
        model.attn_chunk = before
    onnx.checker.check_model(onnx.load(str(path)))


def quantize_int8(src: str | Path, dst: str | Path, block_size: int = 32, extra_exclude: tuple[str, ...] = ()
                  ) -> dict:
    m = onnx.load(str(src))
    excluded = [n.name for n in m.graph.node if n.op_type == "MatMul"
                and (n.name.startswith(HEAD_PREFIXES) or n.name.startswith(extra_exclude or ("\0",)))]
    cfg = mnb.DefaultWeightOnlyQuantConfig(block_size=block_size, is_symmetric=True, accuracy_level=1, bits=8)
    q = mnb.MatMulNBitsQuantizer(m, block_size=block_size, is_symmetric=True, accuracy_level=1,
                                 nodes_to_exclude=excluded, algo_config=cfg)
    q.process()
    q.model.save_model_to_file(str(dst), use_external_data_format=False)
    out = onnx.load(str(dst))
    ops = [n.op_type for n in out.graph.node]
    return {"quantized": ops.count("MatMulNBits"), "matmul_fp32": ops.count("MatMul"), "excluded": excluded,
            "block_size": block_size, "bits": 8, "accuracy_level": 1, "symmetric": True}


def quantize_embed8(src: str | Path, dst: str | Path) -> dict:
    """Token embedding as int8 with one symmetric scale per row: Gather(int8) -> Cast -> Mul(Gather(scale)).
    Standard ONNX ops only (no contrib kernel), so it runs wherever the fp32 Gather did, WASM included."""
    from onnx import helper, numpy_helper

    m = onnx.load(str(src))
    weights = {t.name: t for t in m.graph.initializer}
    nodes = [n for n in m.graph.node if n.op_type == "Gather" and n.input[0] in weights
             and numpy_helper.to_array(weights[n.input[0]]).ndim == 2]
    if len(nodes) != 1:
        raise ValueError(f"expected one embedding Gather, found {[n.name for n in nodes]}")
    node = nodes[0]
    name = node.input[0]
    if sum(name in n.input for n in m.graph.node) != 1:
        raise ValueError(f"{name} is used by more than the embedding Gather")
    w = numpy_helper.to_array(weights[name]).astype(np.float32)
    scale = np.maximum(np.abs(w).max(1, keepdims=True), 1e-12) / 127.0
    q = np.clip(np.rint(w / scale), -127, 127).astype(np.int8)
    m.graph.initializer.remove(weights[name])
    m.graph.initializer.extend([numpy_helper.from_array(q, f"{name}_q8"),
                                numpy_helper.from_array(scale.astype(np.float32), f"{name}_scale")])
    out, ids = node.output[0], node.input[1]
    new = [helper.make_node("Gather", [f"{name}_q8", ids], [f"{out}_q8"], name=f"{node.name}_q8", axis=0),
           helper.make_node("Gather", [f"{name}_scale", ids], [f"{out}_s"], name=f"{node.name}_s", axis=0),
           helper.make_node("Cast", [f"{out}_q8"], [f"{out}_f"], name=f"{node.name}_cast", to=onnx.TensorProto.FLOAT),
           helper.make_node("Mul", [f"{out}_f", f"{out}_s"], [out], name=f"{node.name}_mul")]
    i = list(m.graph.node).index(node)
    m.graph.node.remove(node)
    for j, n in enumerate(new):
        m.graph.node.insert(i + j, n)
    onnx.save(m, str(dst))
    return {"embeddings": 1, "table": name, "bits": 8, "scale": "per row, symmetric"}


def quantize_embed4(src: str | Path, dst: str | Path, block_size: int = 32) -> dict:
    """Second pass on an INT8 model: the token-embedding Gather becomes 4-bit GatherBlockQuantized (onnxruntime
    quantizes Gather to 4 bits only). Other Gathers read shapes, have no constant weight, and are left alone."""
    m = onnx.load(str(src))
    cfg = mnb.DefaultWeightOnlyQuantConfig(block_size=block_size, is_symmetric=True, accuracy_level=1, bits=4,
                                           op_types_to_quantize=("Gather",), quant_axes=(("Gather", 1),))
    q = mnb.MatMulNBitsQuantizer(m, block_size=block_size, is_symmetric=True, accuracy_level=1,
                                 op_types_to_quantize=("Gather",), quant_axes=(("Gather", 1),), algo_config=cfg)
    q.process()
    q.model.save_model_to_file(str(dst), use_external_data_format=False)
    ops = [n.op_type for n in onnx.load(str(dst)).graph.node]
    return {"embeddings": ops.count("GatherBlockQuantized"), "bits": 4, "block_size": block_size, "symmetric": True}
