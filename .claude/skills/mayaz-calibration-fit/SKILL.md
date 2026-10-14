---
name: mayaz-calibration-fit
description: Fit and verify MayaZ post-hoc temperatures (per type × cardinality bucket {2, 3–5, 6–20, 21+}) on the served ONNX logits of calib-dev and check ECE on calib-holdout. Use after any new checkpoint, export or quantization variant, when probabilities look over/under-confident, or when abstain thresholds are discussed.
---

# MayaZ calibration fitter

## Rules
- Fit on the **served** file's logits (the exact ONNX variant the server loads: fp32 for 17M/32M, `int8_embed8` for 68M in V1). Temperatures from torch or another variant do not transfer.
- Fit on `data/mayaz_v1/calib_dev.jsonl` (or the V2 dev split), report on `calib_holdout.jsonl`. The test split, diagnose halves, sealed halves and the pressure set are never used to fit or to pick a threshold.
- One temperature per (type × bucket) where n ≥ `--min-n` (50); smaller cells fall back to the bucket, then the global value. Clamp to [0.5, 5.0]. Loss: NLL (`mayaz.eval.calibration.fit_one`, `fit_temperatures`).
- The format is the one `mayaz.runtime.temperature_for` reads: `{"global", "by_bucket", "by_key"}`. Don't invent a new schema.

## Command

```bash
python scripts/fit_temperatures.py --model <served.onnx> \
    --fit data/mayaz_v1/calib_dev.jsonl --check data/mayaz_v1/calib_holdout.jsonl \
    --out server/artifacts/temperatures-<tier>.json
```
It writes `<out stem>_report.json` with ECE / accuracy / NLL per bucket, before and after, on both halves. ONNX inference over calib is light but not tiny: on this 3.7 GB box use `--limit`-style subsets only for a smoke check and run the full fit on Kaggle CPU; watch the CPU temperature (throttle at ≥ 70 °C).

## Gate
- ECE ≤ 0.05 in every bucket with n ≥ 50 on calib-holdout (report smaller buckets separately as "too small").
- Holdout NLL after ≤ before in every bucket; accuracy unchanged (temperature never changes argmax — a change means a bug).
- Noul (O2): report the share of P(yes) inside 0.2–0.8 and the yes-rate vs gold; target < 40% in the band once contrastive training lands.
- Abstain: report coverage/accuracy at `MAYAZ_MIN_CONFIDENCE` 0.5 and the curve; picking a new default is a user decision.

## Shipping
New temperatures change public outputs. Lab: commit to `server/artifacts/` on the working branch. Public (`public_export/`, HF `temperatures.json`, GitHub release asset): goes through `mayaz-export-publish` and needs user confirmation.
