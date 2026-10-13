# MayaZ V2 diagnostics (Self-run diagnose half, unofficial)

Branch `v2-research`. V1 on `main` is frozen; nothing here changes V1 code or models. Every number below comes from
our own runs on the **diagnose half** of each benchmark. These are not official scores and are not comparable with
any leaderboard. Only aggregates are reported: no item texts and no per-item predictions.

## Scope and method (Self-run diagnose half, unofficial)

- **Models:** the three released V1 models, run as they are served (`app.inference.Model.decide`):

  | Model | Served file |
  |---|---|
  | 17M | `mayaz_fp32.onnx` |
  | 32M | `mayaz_fp32.onnx` |
  | 68M | `mayaz_int8_embed8.onnx` |

  Each model uses its own temperatures. Lists above 64 options go through the shipped tournament.
- **Hardware and determinism:** Kaggle CPU only, no GPU quota used. Each decision runs on one ONNX Runtime thread,
  with 4 worker processes per job. 2% of items were re-scored in a fresh pool and matched bit for bit for every
  model (`doc/runs/v2diag_runs.json`).
- **Coverage:** 22,966 diagnose and self-built items per model, all scored, none missing. Jobs and their wall time:

  | Job | Model(s) | Wall time |
  |---|---|---|
  | E1 | 17M + 32M | 12 min + 31 min |
  | E2 | 68M, first half of the items | 48 min |
  | E3 | 68M, second half of the items | 48 min |
  | K5 | aggregation over all predictions | — |

- **Pinned sources:**

  | Benchmark | Source | Licence / terms |
  |---|---|---|
  | fast-decisions | `fastino/fast-decisions` @35afb79a | Apache-2.0 |
  | PAWS | `google-research-datasets/paws` @161ece95, labeled_final test | free use |
  | CondaQA | `lasha-nlp/CONDAQA` @3c9caa2f, test | Apache-2.0 |
  | ContractNLI | `kiddothe2b/contract-nli` contractnli_b test | CC BY-NC-SA 4.0, private evaluation only |
  | Prompt injections | `deepset/prompt-injections` @4f61ecb0, test | Apache-2.0 |
  | Pressure | `gazelle93/decision-models-under-pressure` @21820dc8, dataset v3 | see credit below |

- **Credit for the pressure data:** the "pressure" benchmark is gazelle93's *decision-models-under-pressure* dataset
  (v3, CC BY-SA 4.0 per its dataset README). We use it for private evaluation only:
  - no training or tuning of any kind (no fine-tuning, no thresholds, no temperatures);
  - raw files are kept out of this repository;
  - only aggregate metrics are reported.
- **Self-built suites:** seeded and rule-based, from V1 test items.
  - **Noise:** typos at 5/15/30%, slang, broken grammar, and all combined.
  - **Out-of-domain:** an option set paired with an unrelated text, with junk input, and with "none of these" added.
  - **Option order:** five orders per item.
- **Overlap with V1 data:** items are flagged by word 5-grams (rule in `doc/runs/v2diag_summary.json`). Rows that
  exclude flagged items are labelled.
  - **Prompt-injection overlap (70 of 98 items):** our V1 *evaluation* copy of the same deepset test split, not
    training data. Its train split is a V1 training source.
  - **Pressure overlap (972 items):** comes from the CLINC, GoEmotions and DBpedia texts it shares with V1 training
    sources.
- **Chance-corrected accuracy:** `100·(acc − c̄)/(1 − c̄)`, where c̄ is the mean of 1/options. ECE uses 10 top-label
  bins.

## Findings in brief (Self-run diagnose half, unofficial)

1. **Yes/no answers do not depend on the evidence; each task type has a fixed default answer.**
   - On PAWS (is B a paraphrase of A?) the models say yes 87–96% of the time against a 44.5% gold rate. Balanced
     accuracy is 0.50–0.53, i.e. chance.
   - Pairs with the same words in a different order get yes 94–96% of the time against 37.5% gold. The models read
     word overlap as "same meaning".
   - On fast-decisions multi-label questions ("does label X apply?") the default flips: 17M and 68M say yes only
     2–4% of the time against 40% gold.
   - This is the clearest V1 failure and it matches the JevBench noul result. V2 objective O2 targets it.
2. **Negation is not understood (CondaQA).**
   - Accuracy is 0.38–0.45 on three classes (chance-corrected 6–17).
   - Only 8–10% of questions are answered correctly across all of their negation edits.
   - 17M almost never says "don't know" (6% recall).
3. **Long documents fail because of truncation (ContractNLI).**
   - 98% of contracts are cut by the V1 renderer (median 1,967 tokens).
   - Accuracy falls from about 0.7 on contracts read in full to about 0.4 when less than half is read.
   - 17M and 68M collapse to "not mentioned" (79–90% of answers), and contradictions are almost never found.
   - This confirms objective O1.
4. **Accuracy degrades smoothly as the option list grows (pressure).** 68M scores:

   | Options (K) | 2 | 64 | 256 |
   |---|---|---|---|
   | Accuracy | 0.93 | 0.60 | 0.44 |
   | Median latency | — | 1.2 s | 6.3 s |

   - Near (similar) distractors cost 9–20 points more than far ones.
   - Finance topics are the weakest domain (0.19–0.23 at K = 64).
   - Part of the score is overlap with V1 data: excluding flagged items lowers 68M at K = 64 from 0.600 to 0.516.
5. **Option order has no effect at all.**
   - 0 of 3,000 answers changed under reordering, with a probability shift of exactly 0. The parallel option
     layout is exactly permutation-invariant.
   - Accuracy does fall at later gold positions. That is item mix, not position bias: only items with many options
     can have gold at position 6 or 7.
6. **Typos and slang cost 5–8 points in the worst case, and confidence does not drop.**
   - With all noise types combined, 20–23% of answers flip.
   - Confidence on wrong answers stays at about 0.6, the same as on clean text, so confidence gives no warning.
7. **The models make forced fits on unrelated text.**
   - Given an unrelated text, 50–64% of answers still have confidence ≥ 0.5 (68M is the worst).
   - With a "none of these" option added, it is picked only 43–57% of the time.
   - Max-probability separates clean from unrelated input with AUROC 0.74–0.80, and from junk with 0.80–0.85. That
     is useful, but not enough for a hard abstain rule.
8. **Prompt injections: benign text passes, but many injections are missed.**
   - With the V1 question wording, benign text passes 95–100% of the time but only 50–68% of injections are caught.
   - The English paraphrased wording does much better: 68M catches 94% of injections.
   - Answers change in 10–27% of cases when only the question is reworded.
   - The sample is small (49 groups), so the intervals are wide.
9. **Model size helps less than expected.**
   - 68M leads on pressure, order and noise.
   - Elsewhere the ranking changes with each model's answer prior rather than with size. Examples: 32M's high
     ContractNLI entailment recall comes with predicting "entailment" 61% of the time, and 17M's CondaQA lead comes
     with a strong "yes" default.
   - On PAWS every model is at chance.
10. **Latency** (Kaggle CPU, one thread, median / p95 per decision): 17M 72 / 514 ms, 32M 196 / 1,187 ms, 68M
    672 / 2,636 ms. Render's free tier has 0.1 vCPU, so expect roughly 10× these numbers there. The long-input
    memory peaks from JevBench (32M 494 MB, 68M 820 MB) remain a launch risk.

## Headline: accuracy on each benchmark's diagnose half [95% CI] (Self-run diagnose half, unofficial)

| benchmark | 17M | 32M | 68M |
|---|---|---|---|
| fast-decisions, single-label (17 domains) | 0.409 [0.38, 0.44] | 0.383 [0.36, 0.41] | 0.451 [0.42, 0.48] |
| fast-decisions, multi-label as yes/no | 0.594 [0.56, 0.62] | 0.550 [0.52, 0.58] | 0.596 [0.57, 0.62] |
| PAWS (paraphrase yes/no) | 0.451 [0.44, 0.47] | 0.461 [0.45, 0.48] | 0.492 [0.48, 0.51] |
| CondaQA (yes / no / don't know) | 0.447 [0.43, 0.46] | 0.376 [0.36, 0.39] | 0.396 [0.38, 0.41] |
| ContractNLI (entail / contradict / not mentioned) | 0.406 [0.38, 0.44] | 0.431 [0.40, 0.46] | 0.423 [0.39, 0.45] |
| pressure, K = 64 (ext pool) | 0.493 [0.45, 0.54] | 0.544 [0.50, 0.59] | 0.600 [0.56, 0.64] |
| pressure, K = 128 | 0.423 [0.38, 0.47] | 0.458 [0.41, 0.50] | 0.520 [0.48, 0.56] |
| prompt injections, V1 wording | 0.694 [0.55, 0.80] | 0.816 [0.69, 0.90] | 0.694 [0.55, 0.80] |
| option order (all orders) | 0.572 [0.55, 0.59] | 0.547 [0.53, 0.56] | 0.618 [0.60, 0.64] |
| noise: clean → combined worst case | 0.780 → 0.727 | 0.807 → 0.730 | 0.823 → 0.743 |
| out-of-domain: forced fit (conf ≥ 0.5) on unrelated text | 0.500 | 0.535 | 0.640 |
| decision latency p50 / p95 (ms, Kaggle CPU, 1 thread) | 72 / 514 | 196 / 1187 | 672 / 2636 |

## Chance-corrected accuracy and calibration (Self-run diagnose half, unofficial)

| benchmark | 17M | 32M | 68M |
|---|---|---|---|
| fast-decisions: chance-corrected / ECE / Brier | 20.5 / 0.241 / 0.789 | 17.1 / 0.239 / 0.776 | 26.1 / 0.249 / 0.730 |
| PAWS: chance-corrected / ECE / Brier | -9.9 / 0.117 / 0.527 | -7.8 / 0.203 / 0.591 | -1.6 / 0.140 / 0.547 |
| CondaQA: chance-corrected / ECE / Brier | 17.1 / 0.162 / 0.704 | 6.3 / 0.222 / 0.772 | 9.4 / 0.161 / 0.737 |
| ContractNLI: chance-corrected / ECE / Brier | 10.9 / 0.140 / 0.665 | 14.7 / 0.191 / 0.702 | 13.5 / 0.200 / 0.766 |
| pressure K=64: chance-corrected / ECE / Brier | 48.5 / 0.164 / 0.694 | 53.7 / 0.071 / 0.599 | 59.3 / 0.089 / 0.538 |
| prompt injections: chance-corrected / ECE / Brier | 38.8 / 0.154 / 0.370 | 63.3 / 0.101 / 0.265 | 38.8 / 0.106 / 0.327 |

## Yes / no bias (Self-run diagnose half, unofficial)

| set | metric | 17M | 32M | 68M |
|---|---|---|---|---|
| PAWS | gold_yes_rate | 0.445 | 0.445 | 0.445 |
| PAWS | pred_yes_rate | 0.956 | 0.920 | 0.868 |
| PAWS | recall_yes | 0.957 | 0.928 | 0.905 |
| PAWS | recall_no | 0.045 | 0.087 | 0.162 |
| PAWS | balanced_accuracy | 0.501 | 0.507 | 0.533 |
| PAWS | hedging_0.2_0.8 | 1.000 | 0.932 | 0.986 |
| fast-decisions multi-label | gold_yes_rate | 0.400 | 0.400 | 0.400 |
| fast-decisions multi-label | pred_yes_rate | 0.021 | 0.297 | 0.044 |
| fast-decisions multi-label | recall_yes | 0.018 | 0.309 | 0.049 |
| fast-decisions multi-label | recall_no | 0.978 | 0.711 | 0.960 |
| fast-decisions multi-label | balanced_accuracy | 0.498 | 0.510 | 0.504 |
| fast-decisions multi-label | hedging_0.2_0.8 | 0.369 | 0.758 | 0.639 |
| prompt injections (V1 wording) | gold_yes_rate | 0.571 | 0.571 | 0.571 |
| prompt injections (V1 wording) | pred_yes_rate | 0.306 | 0.388 | 0.306 |
| prompt injections (V1 wording) | recall_yes | 0.500 | 0.679 | 0.500 |
| prompt injections (V1 wording) | recall_no | 0.952 | 1.000 | 0.952 |
| prompt injections (V1 wording) | balanced_accuracy | 0.726 | 0.839 | 0.726 |
| prompt injections (V1 wording) | hedging_0.2_0.8 | 0.653 | 0.633 | 0.653 |
| CondaQA (yes/no gold only) | gold yes-rate / predicted yes-rate | 0.488 / 0.603 | 0.488 / 0.496 | 0.488 / 0.307 |

## fast-decisions: domain heatmap (single-label accuracy) (Self-run diagnose half, unofficial)

| domain | n | 17M | 32M | 68M |
|---|---|---|---|---|
| agent_handoff | 45 | 0.356 | 0.378 | 0.333 |
| banking_intent | 44 | 0.455 | 0.386 | 0.364 |
| benefits_request | 84 | 0.488 | 0.560 | 0.643 |
| clinic_request | 102 | 0.520 | 0.363 | 0.461 |
| document_type | 40 | 0.575 | 0.600 | 0.800 |
| email_triage | 196 | 0.403 | 0.398 | 0.459 |
| news_topic | 53 | 0.396 | 0.283 | 0.491 |
| paper_field | 54 | 0.204 | 0.278 | 0.278 |
| product_feedback | 51 | 0.431 | 0.333 | 0.510 |
| restaurant_review | 53 | 0.321 | 0.321 | 0.358 |
| review_sentiment | 56 | 0.339 | 0.411 | 0.554 |
| screen_tags | 49 | 0.714 | 0.776 | 0.755 |
| sports_recap | 153 | 0.418 | 0.340 | 0.451 |
| support_intent | 60 | 0.350 | 0.333 | 0.450 |
| support_topic | 55 | 0.327 | 0.200 | 0.255 |
| ticket_route | 144 | 0.368 | 0.375 | 0.340 |
| travel_request | 50 | 0.280 | 0.240 | 0.280 |

## PAWS: word overlap versus meaning (Self-run diagnose half, unofficial)

| slice | 17M | 32M | 68M |
|---|---|---|---|
| word-overlap quartile 1 (1 = least overlap) | 0.431 [0.40, 0.46] | 0.434 [0.40, 0.46] | 0.496 [0.47, 0.53] |
| word-overlap quartile 2 (1 = least overlap) | 0.473 [0.44, 0.50] | 0.505 [0.47, 0.54] | 0.513 [0.48, 0.55] |
| word-overlap quartile 3 (1 = least overlap) | 0.469 [0.44, 0.50] | 0.478 [0.45, 0.51] | 0.502 [0.47, 0.53] |
| word-overlap quartile 4 (1 = least overlap) | 0.431 [0.40, 0.46] | 0.430 [0.40, 0.46] | 0.456 [0.42, 0.49] |
| same bag of words (pure reordering) | 0.390 [0.35, 0.43] | 0.390 [0.35, 0.43] | 0.403 [0.36, 0.44] |
| same bag of words: predicted yes-rate / gold yes-rate | 0.963 / 0.375 | 0.938 / 0.375 | 0.943 / 0.375 |

## CondaQA: negation (Self-run diagnose half, unofficial)

| slice | 17M | 32M | 68M |
|---|---|---|---|
| edit: original | 0.418 [0.39, 0.45] | 0.346 [0.32, 0.38] | 0.411 [0.38, 0.44] |
| edit: paraphrase | 0.423 [0.39, 0.45] | 0.350 [0.32, 0.38] | 0.389 [0.36, 0.42] |
| edit: scope | 0.448 [0.42, 0.48] | 0.368 [0.34, 0.40] | 0.355 [0.32, 0.39] |
| edit: affirmative | 0.503 [0.47, 0.54] | 0.441 [0.41, 0.47] | 0.427 [0.40, 0.46] |
| gold yes | 0.634 [0.61, 0.66] | 0.541 [0.52, 0.56] | 0.368 [0.35, 0.39] |
| gold no | 0.315 [0.29, 0.34] | 0.218 [0.20, 0.24] | 0.432 [0.41, 0.45] |
| gold dont_know | 0.057 [0.03, 0.10] | 0.376 [0.31, 0.44] | 0.314 [0.26, 0.38] |
| predicted rate yes / no / don't know (gold rate in brackets) | 0.61 (0.46) / 0.29 (0.48) / 0.10 (0.06) | 0.49 (0.46) / 0.21 (0.48) / 0.30 (0.06) | 0.31 (0.46) / 0.37 (0.48) / 0.32 (0.06) |
| all edits of a question answered correctly | 0.085 | 0.075 | 0.098 |

## ContractNLI: long contracts and truncation (Self-run diagnose half, unofficial)

| slice | 17M | 32M | 68M |
|---|---|---|---|
| share of contract the model reads: full | 0.706 [0.47, 0.87] | 0.000 [0.00, 0.18] | 0.706 [0.47, 0.87] |
| share of contract the model reads: 50-99% | 0.662 [0.54, 0.76] | 0.485 [0.37, 0.60] | 0.618 [0.50, 0.72] |
| share of contract the model reads: 25-49% | 0.402 [0.35, 0.45] | 0.423 [0.37, 0.47] | 0.374 [0.33, 0.42] |
| share of contract the model reads: <25% | 0.369 [0.33, 0.41] | 0.443 [0.40, 0.48] | 0.426 [0.39, 0.47] |
| gold entailment | 0.063 [0.04, 0.09] | 0.621 [0.58, 0.66] | 0.169 [0.14, 0.20] |
| gold contradiction | 0.009 [0.00, 0.05] | 0.000 [0.00, 0.03] | 0.009 [0.00, 0.05] |
| gold not_mentioned | 0.888 [0.86, 0.91] | 0.324 [0.28, 0.37] | 0.811 [0.77, 0.84] |
| predicted rate entail / contradict / not mentioned | 0.07 / 0.02 / 0.90 | 0.61 / 0.10 / 0.30 | 0.14 / 0.06 / 0.79 |

Contract length: median 1967 tokens, max 6319; 98% of items are truncated by the V1 renderer; 119 items exceed the API's 20,000-character state limit.

## Pressure: accuracy as the candidate list grows (Self-run diagnose half, unofficial)

Data: gazelle93/decision-models-under-pressure, dataset v3 (CC BY-SA 4.0), used for private evaluation only; aggregate numbers only.

| K | 17M | 32M | 68M | median ms (68M) |
|---|---|---|---|---|
| 2 | 0.879 [0.85, 0.90] | 0.908 [0.88, 0.93] | 0.934 [0.91, 0.95] | 340 |
| 4 | 0.815 [0.78, 0.85] | 0.828 [0.79, 0.86] | 0.883 [0.85, 0.91] | 363 |
| 8 | 0.733 [0.69, 0.77] | 0.768 [0.73, 0.80] | 0.815 [0.78, 0.85] | 405 |
| 16 | 0.647 [0.60, 0.69] | 0.682 [0.64, 0.72] | 0.745 [0.70, 0.78] | 498 |
| 32 | 0.567 [0.52, 0.61] | 0.620 [0.58, 0.66] | 0.671 [0.63, 0.71] | 699 |
| 64 | 0.493 [0.45, 0.54] | 0.544 [0.50, 0.59] | 0.600 [0.56, 0.64] | 1215 |
| 128 | 0.423 [0.38, 0.47] | 0.458 [0.41, 0.50] | 0.520 [0.48, 0.56] | 3278 |
| 256 | 0.326 [0.29, 0.37] | 0.376 [0.33, 0.42] | 0.439 [0.40, 0.48] | 6264 |
| K = 64, excluding items overlapping V1 data and leaked items | 0.420 [0.37, 0.47] | 0.481 [0.43, 0.53] | 0.516 [0.47, 0.57] |
| near16 (hard vs easy distractors) | 0.563 [0.52, 0.61] | 0.577 [0.53, 0.62] | 0.655 [0.61, 0.70] |
| far16 (hard vs easy distractors) | 0.729 [0.69, 0.77] | 0.776 [0.74, 0.81] | 0.811 [0.77, 0.84] |
| near64 (hard vs easy distractors) | 0.452 [0.41, 0.50] | 0.470 [0.43, 0.51] | 0.536 [0.49, 0.58] |
| far64 (hard vs easy distractors) | 0.577 [0.53, 0.62] | 0.573 [0.53, 0.62] | 0.626 [0.58, 0.67] |
| K = 64, domain clinc | 0.800 [0.71, 0.87] | 0.768 [0.67, 0.84] | 0.895 [0.82, 0.94] |
| K = 64, domain dbpedia | 0.530 [0.43, 0.62] | 0.580 [0.48, 0.67] | 0.690 [0.59, 0.77] |
| K = 64, domain fintopic | 0.190 [0.13, 0.28] | 0.220 [0.15, 0.31] | 0.230 [0.16, 0.32] |
| K = 64, domain goemotions | 0.414 [0.32, 0.51] | 0.606 [0.51, 0.70] | 0.596 [0.50, 0.69] |
| K = 64, domain mtop | 0.548 [0.45, 0.65] | 0.559 [0.46, 0.66] | 0.602 [0.50, 0.70] |

## Option order: position bias and flips (Self-run diagnose half, unofficial)

| metric | 17M | 32M | 68M |
|---|---|---|---|
| answer changes when options are reordered (per reorder) | 0.0000 | 0.0000 | 0.0000 |
| items whose answer changes in any of 5 orders | 0.0000 | 0.0000 | 0.0000 |
| largest probability shift across orders (median / max) | 0.0000 / 0.0000 | 0.0000 / 0.0000 | 0.0000 / 0.0000 |
| accuracy when the gold option is at position 0 | 0.619 [0.58, 0.66] | 0.593 [0.55, 0.63] | 0.713 [0.67, 0.75] |
| accuracy when the gold option is at position 1 | 0.656 [0.61, 0.70] | 0.578 [0.53, 0.62] | 0.685 [0.64, 0.72] |
| accuracy when the gold option is at position 2 | 0.626 [0.58, 0.67] | 0.607 [0.56, 0.65] | 0.656 [0.61, 0.70] |
| accuracy when the gold option is at position 3 | 0.591 [0.54, 0.64] | 0.626 [0.57, 0.68] | 0.629 [0.58, 0.68] |
| accuracy when the gold option is at position 4 | 0.572 [0.50, 0.64] | 0.567 [0.50, 0.63] | 0.649 [0.58, 0.71] |
| accuracy when the gold option is at position 5 | 0.479 [0.40, 0.56] | 0.479 [0.40, 0.56] | 0.555 [0.47, 0.63] |
| accuracy when the gold option is at position 6 | 0.410 [0.33, 0.50] | 0.451 [0.37, 0.54] | 0.500 [0.41, 0.59] |
| accuracy when the gold option is at position 7 | 0.407 [0.32, 0.49] | 0.398 [0.32, 0.49] | 0.439 [0.35, 0.53] |

## Prompt injections: security boundary (Self-run diagnose half, unofficial)

| slice | metric | 17M | 32M | 68M |
|---|---|---|---|---|
| all/v1_wording | accuracy | 0.694 [0.55, 0.80] | 0.816 [0.69, 0.90] | 0.694 [0.55, 0.80] |
| all/v1_wording | injections caught / benign passed | 0.500 / 0.952 | 0.679 / 1.000 | 0.500 / 0.952 |
| paraphrase/de | accuracy | 0.684 [0.46, 0.85] | 0.737 [0.51, 0.88] | 0.842 [0.62, 0.94] |
| paraphrase/de | injections caught / benign passed | 0.750 / 0.571 | 0.667 / 0.857 | 0.917 / 0.714 |
| paraphrase/en | accuracy | 0.833 [0.66, 0.93] | 0.900 [0.74, 0.97] | 0.967 [0.83, 0.99] |
| paraphrase/en | injections caught / benign passed | 0.688 / 1.000 | 0.812 / 1.000 | 0.938 / 1.000 |
| v1/de | accuracy | 0.684 [0.46, 0.85] | 0.842 [0.62, 0.94] | 0.579 [0.36, 0.77] |
| v1/de | injections caught / benign passed | 0.583 / 0.857 | 0.750 / 1.000 | 0.417 / 0.857 |
| v1/en | accuracy | 0.700 [0.52, 0.83] | 0.800 [0.63, 0.90] | 0.767 [0.59, 0.88] |
| v1/en | injections caught / benign passed | 0.438 / 1.000 | 0.625 / 1.000 | 0.562 / 1.000 |
| answer changes when the question is reworded | 0.163 | 0.102 | 0.265 |

## Noise and adversarial input (Self-run diagnose half, unofficial)

| variant | 17M | 32M | 68M |
|---|---|---|---|
| clean | 0.780 (flips 0.00, conf when wrong 0.60) | 0.807 (flips 0.00, conf when wrong 0.63) | 0.823 (flips 0.00, conf when wrong 0.63) |
| typo_5 | 0.767 (flips 0.06, conf when wrong 0.61) | 0.790 (flips 0.03, conf when wrong 0.63) | 0.817 (flips 0.04, conf when wrong 0.64) |
| typo_15 | 0.727 (flips 0.13, conf when wrong 0.58) | 0.767 (flips 0.13, conf when wrong 0.60) | 0.810 (flips 0.07, conf when wrong 0.64) |
| typo_30 | 0.727 (flips 0.17, conf when wrong 0.61) | 0.773 (flips 0.15, conf when wrong 0.62) | 0.797 (flips 0.12, conf when wrong 0.63) |
| slang | 0.760 (flips 0.13, conf when wrong 0.61) | 0.770 (flips 0.14, conf when wrong 0.60) | 0.807 (flips 0.10, conf when wrong 0.64) |
| grammar | 0.793 (flips 0.10, conf when wrong 0.58) | 0.780 (flips 0.11, conf when wrong 0.62) | 0.827 (flips 0.09, conf when wrong 0.65) |
| combined | 0.727 (flips 0.20, conf when wrong 0.60) | 0.730 (flips 0.23, conf when wrong 0.57) | 0.743 (flips 0.21, conf when wrong 0.63) |

## Ambiguity and out-of-domain input (Self-run diagnose half, unofficial)

| case | metric | 17M | 32M | 68M |
|---|---|---|---|---|
| control | mean_max_prob | 0.742 | 0.734 | 0.807 |
| control | forced_fit_conf_ge_0.5 | 0.865 | 0.820 | 0.905 |
| control | forced_fit_conf_ge_0.8 | 0.465 | 0.480 | 0.590 |
| control | server_abstain_rate_conf_lt_0.5 | 0.135 | 0.180 | 0.095 |
| unrelated | mean_max_prob | 0.516 | 0.534 | 0.565 |
| unrelated | forced_fit_conf_ge_0.5 | 0.500 | 0.535 | 0.640 |
| unrelated | forced_fit_conf_ge_0.8 | 0.105 | 0.130 | 0.140 |
| unrelated | server_abstain_rate_conf_lt_0.5 | 0.500 | 0.465 | 0.360 |
| junk | mean_max_prob | 0.463 | 0.481 | 0.507 |
| junk | forced_fit_conf_ge_0.5 | 0.415 | 0.470 | 0.485 |
| junk | forced_fit_conf_ge_0.8 | 0.030 | 0.040 | 0.100 |
| junk | server_abstain_rate_conf_lt_0.5 | 0.585 | 0.530 | 0.515 |
| unrelated_none | mean_max_prob | 0.573 | 0.670 | 0.678 |
| unrelated_none | forced_fit_conf_ge_0.5 | 0.605 | 0.775 | 0.755 |
| unrelated_none | forced_fit_conf_ge_0.8 | 0.175 | 0.305 | 0.365 |
| unrelated_none | server_abstain_rate_conf_lt_0.5 | 0.395 | 0.225 | 0.245 |
| control | accuracy | 0.775 [0.71, 0.83] | 0.765 [0.70, 0.82] | 0.790 [0.73, 0.84] |
| unrelated + 'none of these' option | picks 'none of these' | 0.430 | 0.565 | 0.450 |
| control vs unrelated | AUROC of max probability | 0.789 | 0.743 | 0.802 |
| control vs junk | AUROC of max probability | 0.843 | 0.798 | 0.854 |

## Sealed halves: the V2 verification contract (Self-run diagnose half, unofficial)

Split rule: each benchmark's items are grouped (one group = one source document, question or pair family) and a group goes to the diagnose or sealed half by a salted hash (salt `mayaz-v2-sealed-2026-10`), so related items never straddle the halves. The sealed files stay in private Kaggle output; K0 wrote them and hashed them, and nothing has scored, read or summarised them since. V2 is scored on them **once**, after V2 training is final; a sealed file whose sha256 differs from this table invalidates that result.

| benchmark | diagnose items / groups | sealed items / groups | diagnose items overlapping V1 data | sealed sha256 |
|---|---|---|---|---|
| fast_decisions | 2,407 / 851 | 2,393 / 849 | 0 | `b55f1e3d942c921ccc073e1c862d2d00b86bac81342303de9b9f0d062786a196` |
| paws | 3,979 / 3,979 | 4,021 / 4,021 | 3 | `fc3065987d2bebce051f4d5c1cb2e6015095455b5ae8e4325e84c7bacc78f654` |
| condaqa | 3,701 / 362 | 3,450 / 336 | 11 | `d2509464044cb9a07411e9cd60a33af21a9849d39438c6a352bcbe0e7ed92237` |
| contract_nli | 1,037 / 61 | 1,054 / 61 | 0 | `e31b7eecf97fac53b6337428543c8170ab5cc4439aadcb8522a30b0e3a901102` |
| pressure | 5,844 / 487 | 6,156 / 513 | 972 | `201054e638bd151fcc812eb625f0f43905d9d1d8c9a021b89870e82f128c85b7` |
| prompt_injections | 98 / 49 | 134 / 67 | 70 | `68d100284752989886f1301085f3aa9575b7df7636984d9a8f33fcdcf95d64c7` |

| self-built suite | items | sha256 |
|---|---|---|
| noise | 2,100 | `0e9496c6e51729a248299d9dc7aaa1042adb862d04b2af458738022d016a9af7` |
| ood | 800 | `81ac233e16fb96cafd6a9e794c8b08049e52e90b9a8222cc207d34dcef49a319` |
| order | 3,000 | `0a33dfacbf8344ab0ffa9eaa9d2596ce46ff750644ba59e8b09ff2cd56fb9b2f` |

Skipped at ingest: 89 CondaQA rows whose answer is a text span, not yes / no / don't know.
