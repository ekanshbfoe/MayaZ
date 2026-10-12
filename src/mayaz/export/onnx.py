"""M4.1 / M4.2: export MayaZ to ONNX (opset 17, TorchScript exporter) and quantize weights only to INT8.

The graph is exactly what the server runs: structural masks are built inside it from segment and position ids,
and its output is raw logits (temperature and softmax stay in the server, so recalibration needs no re-export).
Weight-only MatMulNBits (bits 8, symmetric, accuracy_level 1): activations stay fp32, because ModernBERT-style
activation outliers break activation quantization. The head's projections stay fp32 (tiny, and they set the
final scores); the bilinear scorer is an Einsum, which the quantizer does not touch.
"""
from __future__ import annotations

from pathlib import Path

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


def export_onnx(model, path: str | Path, sample_item: dict) -> None:
    """sample_item: a real item with >= 3 options, so no shape is traced as a constant."""
    if len(sample_item["options"]) < 3:
        raise ValueError("trace with at least 3 options")
    model = model.eval().float()
    b = collate([render_item(sample_item, TextEncoder())])
    args = tuple(torch.from_numpy(b[k]) for k in INPUT_NAMES)
    with torch.no_grad():
        torch.onnx.export(model, args, str(path), opset_version=OPSET, dynamo=False, input_names=list(INPUT_NAMES),
                          output_names=["logits"], dynamic_axes=DYNAMIC, do_constant_folding=True,
                          external_data=False)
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
