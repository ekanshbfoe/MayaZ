# v1 held-out evaluation (M3.6)

Frozen v1 checkpoint (`ckpt_133686.pt`, sha256 `e9b237d0…edeba`), evaluated once on the test split and the eval sets
after the user's approval (2026-10-11). Kaggle kernel `oceanhave/mayaz-train-heldout`, T4, fp16; script
`scripts/evaluate_heldout.py`. Raw metrics: `doc/runs/v1_heldout_metrics.json`. These numbers are never used to select
v2 candidates (calib-dev selects, calib-holdout compares).

## Headline

| Split | n | Accuracy | 95% CI | KL | Brier | ECE raw → calibrated |
|---|---|---|---|---|---|---|
| Internal test (5% group split) | 2,485 | **0.781** | 0.765–0.797 | 0.248 | 0.120 | 0.068 → 0.044 |
| **typed-decisions test (official)** | 2,000 | **0.732** | 0.712–0.751 | 0.136 | 0.074 | 0.125 → 0.093 |

typed-decisions against published rows (`doc/BASELINES.md`): Jev 1.13.0 0.727 (KL 1.442, Brier 0.148), teacher
self-agreement ceiling 0.735, Laya 0.766, meraGPT 0.768. **v1 misses the 0.77 gate.** Per the locked decision this
triggers the `ettin-encoder-68m` fallback, which is now part of the V2.8 experiment job (runs F68_v1 / F68_v2).
By type: choice 0.725 (600), yes/no 0.795 (600), score 0.690 (800).

## Position bias

The model is permutation-equivariant by construction. Re-scoring the test split under 3 random option shuffles
changes the argmax on 2 of 7,455 items (0.03%), max |Δp| 0.003 (fp16 noise). Accuracy by gold index does spread by
0.22 (index 0–1: 0.81–0.83; index 4: 0.61), but that is item mix, not position: gold sits at index 3–4 only in 4–5
option items (mostly ordinal ratings), which are harder. The shuffle test is the meaningful position-bias measure.

## Calibration (M3.5, temperatures fitted on calib-dev fp32 served logits)

| Test bucket | n | Accuracy | ECE raw | ECE calibrated | ≤ 0.05 |
|---|---|---|---|---|---|
| 2 | 948 | 0.846 | 0.034 | 0.035 | yes |
| 3–5 | 883 | 0.726 | 0.054 | 0.067 | **no** |
| 6–20 | 400 | 0.785 | 0.121 | 0.038 | yes |
| 21+ | 254 | 0.728 | 0.227 | 0.057 | **no** |
| all | 2,485 | 0.781 | 0.068 | 0.044 | yes |

The M3.5 gate (≤ 0.05 in every bucket) is not met for 3–5 and 21+. Temperatures were not re-tuned on test.

## Balanced vs hard-negative items (internal test)

Hard-negative subsets 0.808 (1,389), balanced subsets 0.748 (1,096).

## Internal test by source

| Source | n | Acc | | Source | n | Acc |
|---|---|---|---|---|---|---|
| dbpedia14 | 206 | 0.966 | | snli | 191 | 0.754 |
| jailbreak | 45 | 0.978 | | boolq | 168 | 0.714 |
| prompt_injections | 18 | 1.000 | | typed_decisions | 305 | 0.692 |
| clinc150 | 274 | 0.887 | | go_emotions | 190 | 0.590 |
| massive | 248 | 0.859 | | amazon_reviews | 186 | 0.527 |
| banking77 | 314 | 0.850 | | aegis | 140 | 0.793 |
| cfpb | 200 | 0.810 | | | | |

## Eval sets (full label sets; banking77 / clinc150 through the single-model tournament)

| Set | n | Accuracy | Note |
|---|---|---|---|
| dbpedia14 | 2,000 | 0.975 | |
| jailbreak | 262 | 0.992 | |
| banking77 (77-way) | 3,076 | 0.819 | tournament |
| prompt_injections | 73 | 0.822 | |
| aegis | 1,928 | 0.772 | |
| massive (60-way) | 2,000 | 0.753 | |
| clinc150 (151-way incl. oos) | 2,000 | 0.748 | tournament |
| snli | 2,000 | 0.742 | |
| boolq | 2,000 | 0.651 | |
| go_emotions (28-way) | 2,000 | 0.529 | |
| amazon_reviews (5 stars) | 2,000 | 0.503 | |
| dair_emotion | 2,000 | 0.452 | zero-shot source (never trained) |
| ag_news | 2,000 | 0.357 | zero-shot source |
| sst5 | 2,000 | 0.355 | zero-shot source |

The zero-shot sources (eval-only, non-commercial licences, never redistributed) show the model does not transfer to
unseen label sets well; this is out of scope for v1's training mix.
