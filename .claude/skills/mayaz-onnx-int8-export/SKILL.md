---
name: mayaz-onnx-int8-export
description: Export the trained MayaZ PyTorch model (ettin-encoder / ModernBERT backbone plus decision head) to ONNX at opset 17, then apply weight-only INT8 quantization with ONNX Runtime's MatMulNBits while keeping activations in fp32, and prove the quantized model still agrees with the original. Use for any PyTorch→ONNX export, quantization, or "the ONNX model gives different answers" debugging in MayaZ.
---

# MayaZ: PyTorch → ONNX (opset 17) → weight-only INT8

The order is fixed: **export fp32 → verify fp32 → quantize → verify INT8 → measure size, memory and latency**. Never quantize a graph that hasn't passed the fp32 check, or you can't tell export bugs from quantization damage.

## Why weight-only

Laya's measurements (see `doc/Research`) show the fp32 ONNX export matching PyTorch 100% of the time. Standard `quantize_dynamic` (per-channel INT8) dropped agreement to 32%, and per-tensor only recovered it to 67%. The cause is activation outliers in ModernBERT-style encoders: quantizing activations to int8 clips them. So:

- **Never use `quantize_dynamic` or `quantize_static` on this model.**
- Use `MatMulNBits`, which quantizes **weights only**, block-wise.
- Keep activation compute in fp32: `accuracy_level` must be **0 or 1**. Level 4 quantizes activations to int8 inside the kernel, which brings back the outlier problem.

## 1. Export wrapper

Export a single `nn.Module` that contains exactly what the server will run: encoder, head, and gathering the logits at the option-marker positions. Its outputs are **raw logits** (the server applies temperature and softmax), so calibration temperatures can change without re-exporting.

```python
model = load_mayaz(ckpt, attn_implementation="sdpa")  # never flash_attention_2: it has no ONNX path
model.eval()

class ExportWrapper(torch.nn.Module):
    def __init__(self, m): super().__init__(); self.m = m
    def forward(self, input_ids, attention_mask, option_positions, option_mask):
        return self.m(input_ids, attention_mask, option_positions, option_mask)  # -> logits [B, K]

with torch.no_grad():
    torch.onnx.export(
        ExportWrapper(model), sample_inputs, "artifacts/mayaz_fp32.onnx",
        opset_version=17, dynamo=False,
        input_names=["input_ids", "attention_mask", "option_positions", "option_mask"],
        output_names=["logits"],
        dynamic_axes={"input_ids": {0: "b", 1: "seq"}, "attention_mask": {0: "b", 1: "seq"},
                      "option_positions": {0: "b", 1: "k"}, "option_mask": {0: "b", 1: "k"},
                      "logits": {0: "b", 1: "k"}},
        do_constant_folding=True,
    )
```

- `dynamo=False` selects the TorchScript exporter, which honours opset 17. The dynamo exporter targets opset 18+. If the installed torch no longer has the TorchScript exporter, **stop and tell the user**: switching to opset 18 is fine for ONNX Runtime, but it's their call.
- Build `sample_inputs` from a real rendered item with **≥3 options and a non-trivial length**. Tracing with K=2 or a tiny sequence can hard-code shapes.
- Then run `onnx.checker.check_model` and `onnxruntime.InferenceSession` on the file.
- Masked option slots must use a large finite negative value (−1e4), not `-inf`, so the export and the softmax stay NaN-free.

## 2. fp32 parity gate

On at least 500 **real held-out** items (from the `test` split), at batch size 1 with no padding:

| Metric | Required |
|---|---|
| top-1 agreement, ONNX fp32 vs PyTorch | 100% |
| max \|Δlogit\| | < 1e-3 |

If this fails, the bug is in the export (attention implementation, a hard-coded shape, masking), not in quantization. Fix it before going further.

## 3. Weight-only INT8 with MatMulNBits

The API has moved between ONNX Runtime releases. **Print the installed signature first** rather than relying on memory:

```bash
python -c "import onnxruntime as o, inspect; from onnxruntime.quantization import matmul_nbits_quantizer as q; print(o.__version__); print(inspect.signature(q.MatMulNBitsQuantizer.__init__)); print([n for n in dir(q) if 'Config' in n])"
```

Then configure for these targets:

- `bits=8` (8-bit weights; 4 is the default in many versions). If this ONNX Runtime version can't produce 8-bit MatMulNBits, upgrade it. Do not fall back to dynamic quantization.
- `block_size=32` to start (smaller blocks are more accurate and slightly larger), `is_symmetric=True`, `accuracy_level=1`.
- Use `nodes_to_exclude` for the **decision head's final scorer MatMul(s)**, which stay fp32 (they're tiny). If agreement is short of target, also exclude the first and last encoder layers' MatMuls.
- The embedding `Gather` stays fp32 by default. Check the size budget: fp32 embeddings cost about 4 × vocab (50,368) × hidden bytes. Only add `Gather` to the quantized op types if the file is over 150 MB, and re-run the gate after doing so.

```python
quant = MatMulNBitsQuantizer(onnx.load("artifacts/mayaz_fp32.onnx"), ...)  # args per the printed signature
quant.process()
quant.model.save_model_to_file("artifacts/mayaz_int8.onnx", use_external_data_format=False)
```

Then confirm what changed: count `MatMulNBits` nodes against the remaining `MatMul` nodes, and list the ones you excluded.

## 4. INT8 acceptance gate

Use the same 500+ held-out items at batch size 1. Compare **INT8 against fp32 ONNX** and against the soft labels:

| Metric | Target (confirm with user) |
|---|---|
| **argmax agreement, INT8 ONNX vs unquantized PyTorch** | **≥ 95% (hard gate, project spec)**, reported overall and per cardinality bucket |
| argmax agreement with fp32 ONNX | reported; below 99% means the quantization is doing real damage, so investigate even if the hard gate passes |
| mean \|Δp(max)\| | < 0.02 |
| accuracy vs `gold` | within 0.5 pt of fp32 |
| ECE after temperature (calib split) | within 0.01 of fp32 |
| file size | < 150 MB |

If it fails, work through these in order: smaller `block_size` → exclude more layers → (last resort) quantization-aware fine-tuning on Kaggle. Report every attempt's numbers in a table.

## 5. Target-hardware check

Benchmark both fp32 and INT8 under the real constraints, because INT8 can be **slower** on some CPUs (ONNX Runtime issue #12854):

```bash
docker run --rm --cpus=0.1 -m 512m -v $PWD/artifacts:/a python:3.12-slim bash -c \
  "pip -q install onnxruntime==<SAME_VERSION> numpy tokenizers && python /a/bench.py"
```

The benchmark (`bench.py`) creates the session with `intra_op_num_threads=1` and reports p50/p95 latency over 50 runs on real items, plus peak memory (`VmHWM` from `/proc/self/status`) after load and after inference.

## Deliverables

- `artifacts/mayaz_int8.onnx`
- `artifacts/tokenizer.json`
- `artifacts/temperatures.json` (per cardinality bucket {2, 3–5, 6–20, 21+}, fitted on the calib split)
- `artifacts/EXPORT_REPORT.md`: torch, onnx and onnxruntime versions; opset; quantizer arguments; excluded nodes; both gate tables; size; latency; memory.

**Pin the exact `onnxruntime` version** in the report. The server must use the same version (see the `mayaz-lean-deploy` skill).
