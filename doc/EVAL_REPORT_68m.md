# MayaZ-68M held-out evaluation (family K3)

Checkpoint: F68_v1 (`jhu-clsp/ettin-encoder-68m`, v1 data, 3 epochs, 71,688,192 parameters), frozen in
`artifacts/f68_v1/` (sha256 `6e005ecb…c12c`) and private Kaggle dataset `oceanhave/mayaz-68m-f68v1`.
Run once on Kaggle (`mayaz-train-heldout-68m-f68v1`, user-requested "run K3 first"), same code and items as the
v1-32m M3.6 run. Comparison: `scripts/compare_heldout.py`, paired bootstrap (10,000 resamples of items) on identical
item ids. Raw temperatures (T = 1) for both models.

## Decision (rule fixed in the plan before the run)

Distil only if the 68M − 32M paired gain has a 95% lower bound > 0 on **both** the internal test and typed_decisions.

- internal test: **+3.18 pt [+1.81, +4.59]**
- typed_decisions: **+3.15 pt [+1.40, +4.85]**

→ **Proceed with distillation (K1, K2).**

## Generalisation

| | calib-holdout | internal test | typed_decisions test |
|---|---|---|---|
| v1-32m | .785 | .7815 | .732 |
| 68M | .807 | **.8133** | **.7635** |

68M does not lose accuracy from calib-holdout to the internal test (.807 → .813). Its typed_decisions calib slice
(.877, n = 130) overstated the official benchmark (.7635, n = 2,000), as it did for 32m (.804 → .732).
**68M still misses the 0.77 typed-decisions target, by 0.65 pt** (choice .729, noul .849, score .724, MAE .438).

## Per set (accuracy, argmax vs gold)

| set | n | v1-32m | 68M | gain [95% CI] |
|---|---|---|---|---|
| aegis | 1,928 | 0.772 | 0.798 | +0.025 [+0.009, +0.041] |
| ag_news | 2,000 | 0.357 | 0.651 | +0.294 [+0.263, +0.325] |
| amazon_reviews | 2,000 | 0.503 | 0.554 | +0.051 [+0.030, +0.073] |
| banking77 | 3,076 | 0.819 | 0.853 | +0.035 [+0.023, +0.046] |
| boolq | 2,000 | 0.651 | 0.752 | +0.101 [+0.078, +0.124] |
| clinc150 | 2,000 | 0.748 | 0.798 | +0.051 [+0.032, +0.070] |
| dair_emotion | 2,000 | 0.452 | 0.501 | +0.049 [+0.026, +0.072] |
| dbpedia14 | 2,000 | 0.975 | 0.982 | +0.007 [+0.001, +0.012] |
| go_emotions | 2,000 | 0.529 | 0.544 | +0.015 [-0.005, +0.035] |
| jailbreak | 262 | 0.992 | 0.981 | -0.011 [-0.027, +0.000] |
| massive | 2,000 | 0.753 | 0.784 | +0.031 [+0.015, +0.047] |
| prompt_injections | 73 | 0.822 | 0.808 | -0.014 [-0.096, +0.068] |
| snli | 2,000 | 0.742 | 0.809 | +0.068 [+0.050, +0.086] |
| sst5 | 2,000 | 0.355 | 0.425 | +0.070 [+0.042, +0.098] |
| test | 2,485 | 0.781 | 0.813 | +0.032 [+0.018, +0.046] |
| typed_decisions | 2,000 | 0.732 | 0.763 | +0.031 [+0.014, +0.048] |
| **non-subjective eval, micro** | 17,339 | 0.737 | 0.809 | +0.072 [+0.066, +0.079] |

Internal test: KL 0.248 → 0.187, Brier 0.120 → 0.092.
typed_decisions: KL 0.136 → 0.104, Brier 0.074 → 0.057.

Only jailbreak (−1.1 pt, CI touches 0) and prompt_injections (−1.4 pt, n = 73, CI ±8 pt) are lower; neither is
significant. go_emotions is the only other set whose CI includes 0.

## Order robustness

Shuffled options: 0.01% argmax flips (1 / 7,455), max |Δp| 0.0026.
Accuracy by gold position on the internal test spreads 0.217 (0 → 4: .846, .852, .764, .710, .635);
as for v1, this tracks the item mix (more options ⇒ later positions exist and the item is harder), not order bias,
since shuffling flips almost nothing.

Files: `doc/runs/68m_heldout_metrics.json` (paired comparison), `runs/heldout_68m/` (raw outputs, private).
Eval-only non-commercial sets (ag_news, sst5, dair_emotion) are reported here privately and never released.
