# Baselines (M1.0)

Headline benchmark: `LocalLLaMA/typed-decisions` test split, 400 cases / 2,000 decisions.
Our harness: `src/mayaz/eval/metrics.py`; reproduce with `PYTHONPATH=src python scripts/baselines.py`.

## Reference rows scored by our harness

| Model | Accuracy | KL from gold | Brier | ECE (10-bin) |
|---|---|---|---|---|
| Uniform | 0.318 | **0.444** | **0.238** | 0.000 |
| Prior (mean train gold per question) | 0.479 | 0.327 | 0.181 | 0.034 |

KL and Brier match the dataset card's Uniform row exactly (0.444 / 0.238), so those two metrics are directly
comparable with the card. The card's Uniform accuracy (0.308) and ECE (0.169) use an undocumented tie-breaking and
binning rule; our accuracy splits credit on ties and our ECE uses top-label confidence, so **accuracy and ECE are
only comparable with the card for models that do not produce ties**, which is every trained model. The card's
Prior uses argmax label frequencies (0.470 / 0.347 / 0.189); ours uses mean soft gold, so it is a slightly
stronger prior.

## Published rows (not re-run by us)

| Model | Mode | Accuracy | KL | Brier | ECE |
|---|---|---|---|---|---|
| Teacher self-agreement ceiling | reference | 0.735 | – | – | – |
| Jev 1.13.0 | zero-shot | 0.727 | 1.442 | 0.148 | 0.144 |
| meraGPT Decider 1 | zero-shot | 0.768 | 0.096 | 0.052 | 0.180 |
| Laya typed-decisions (421M) | fitted on train | **0.766** | – | – | – |
| soft-decider-421m | fitted on train | 0.774 | – | – | – |
| OpenDecider-nano (400M encoder) | fitted on train | 0.796 | 0.079 | 0.043 | – |
| Phocinae-Largha-150M (mmBERT-small) | fitted on train | 0.906 | 0.055 | 0.025 | – |
| ModernBERT-base 149M specialist | fitted per workflow | 0.646 | 0.223 | 0.119 | 0.179 |
| Bekko System One v0 68M | trained on train + other | 0.537 | 0.293 | 0.160 | 0.116 |
| Bekko System One v0 17M | trained on train + other | 0.483 | 0.344 | 0.203 | 0.136 |

**MayaZ target:** ≥ 0.77 accuracy on this split (beats Laya's 0.766). Report KL and Brier alongside.

## Banking77 (full 77-way test)

| Model | Accuracy | Source |
|---|---|---|
| Jev 1.13.0 | 0.763 / 0.778 / 0.79 | nibzard S1 / laya #102 / jevai.tools |
| Laya default / head_max_len 512 / tournament | 0.425 / 0.543 / 0.610 | Laya BENCHMARKS, #102, #950 |
| **MayaZ target (in-domain)** | ≥ 0.77 | — |
