# v1 ONNX export (M4.1, M4.2)

`scripts/export_onnx.py --ckpt artifacts/v1_baseline/ckpt_133686.pt --out artifacts/onnx --n 1000`; raw report
`doc/runs/v1_export_report.json`. Gate items: 1,000 calib items, 250 per cardinality bucket, batch 1, CPU.

| | |
|---|---|
| Versions | torch 2.14.1+cpu, onnx 1.19.1, **onnxruntime 1.23.2** (server pins the same), opset 17, TorchScript exporter |
| Graph | inputs `input_ids, position_ids, segment_ids, q_mask, opt_start, opt_end, opt_mask`; output raw `logits` [B, K], -1e4 in padded slots; structural attention masks built inside the graph |
| Export fix | identity mask built from `arange` instead of `torch.eye` (ONNX Runtime has no bool EyeLike kernel); numerically identical |
| INT8 | weight-only MatMulNBits, bits 8, block 32, symmetric, accuracy_level 1; 44 MatMuls quantized, 23 activation MatMuls fp32, `/proj_v/MatMul` excluded (head); `proj_q` is a Gemm and the bilinear scorer an Einsum, both untouched |
| Files | `mayaz_fp32.onnx` 129.5 MB (sha256 `9e3dea77…c6a1`), `mayaz_int8.onnx` 91.7 MB (sha256 `918c4411…ae0b`) |
| Hosted | private GitHub release `v1-onnx` (asset re-downloaded and sha256-verified) |

## Gates

| Gate | Result | |
|---|---|---|
| M4.1 fp32 ONNX vs PyTorch argmax | 100.0% (1,000/1,000) | pass |
| M4.1 max \|Δlogit\| < 1e-3 | 3e-5 | pass |
| M4.2 INT8 vs PyTorch argmax ≥ 95% (hard) | **99.1%** (2: 100.0, 3–5: 98.8, 6–20: 99.6, 21+: 98.0) | pass |
| M4.2 INT8 vs fp32 ONNX ≥ 99% (target) | 99.1% | pass |
| M4.2 mean \|Δp(max)\| < 0.02 | 0.006 | pass |
| M4.2 accuracy within 0.5 pt | 0.778 → 0.774 | pass |
| M4.2 file < 150 MB | 91.7 MB | pass |

## Ship decision (locked rule: the faster of fp32 / INT8 inside 400 MB RSS)

Measured with the real server under 512 MB / 10% CPU (see `server/DEPLOY_REPORT.md`): fp32 p50 1.50 s, p95 5.31 s,
peak 353 MB; INT8 p50 2.25 s, p95 6.30 s, peak 304 MB. **fp32 ships**; INT8 is the fallback if Render's memory
headroom turns out tighter than measured. Temperatures were refitted on the fp32 served logits.
