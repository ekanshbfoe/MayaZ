# v1 baseline (frozen 2026-10-11)

The M3.4 model is the reference every v2 candidate must beat. Do not overwrite or delete any copy without the
user's approval.

| | |
|---|---|
| Model | ettin-encoder-32m + MayaZ head, 33,877,248 params, fp32 state_dict |
| Training | Kaggle T4, kernel `oceanhave/mayaz-train-full`, 3 epochs, 133,686 samples, 706 s |
| Calib (2,538 items) | accuracy 0.7880, soft-CE 0.8414, Brier 0.1184, KL 0.2368, ECE 0.071 (uncalibrated) |
| Test splits | not evaluated (waiting on the user's gate) |
| Checkpoint sha256 | `e9b237d0a9c944b61f1f37c1574b3790d1d1fe66371645dd41eb33b2838edeba` (`ckpt_133686.pt`) |

## Copies (each verified by re-download + sha256)

1. Local: `artifacts/v1_baseline/` (gitignored), with `SHA256SUMS` for every file
2. Git tag `v1-baseline-788` (on ce353b2) and the private GitHub release of the same name, with assets
   `ckpt_133686.pt`, `metrics.json`, `summary.json`, `step_losses.json`, `val_predictions.jsonl`,
   `failing_cases.json`, `SHA256SUMS`
3. Private Kaggle dataset `oceanhave/mayaz-v1-baseline` (same files)
4. Output of the Kaggle kernel `oceanhave/mayaz-train-full`

Reload check: the checkpoint downloaded from the GitHub release reproduces the saved predictions on the first 200
calib items (200/200 argmax agreement, max |Δp| 0.0013, which is the fp16 GPU vs fp32 CPU difference).

## Reload

```bash
gh release download v1-baseline-788 --repo ekanshbfoe/MayaZ -p ckpt_133686.pt -D artifacts/v1_baseline
# or: kaggle datasets download oceanhave/mayaz-v1-baseline -f ckpt_133686.pt -p artifacts/v1_baseline
sha256sum -c artifacts/v1_baseline/SHA256SUMS
```

```python
ck = torch.load("artifacts/v1_baseline/ckpt_133686.pt", map_location="cpu", weights_only=False)
model = MayaZ(EncoderConfig(**ck["enc_cfg"]), HeadConfig(**ck["head_cfg"]))
model.load_state_dict(ck["model"])
```
