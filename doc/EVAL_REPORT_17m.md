# MayaZ-17M held-out evaluation (family K3b)

Checkpoint: S17_cf5 (`jhu-clsp/ettin-encoder-17m`, 17,684,480 parameters), distilled from the cross-fit 68M
teachers (α 0.5, τ 2), 5 epochs, lr_encoder 1e-4; frozen in `artifacts/s17_cf5/` (sha256 `8eeac8b3…af2d`) and
private Kaggle dataset `oceanhave/mayaz-17m-s17cf5`. Selected on calib-dev (best of S17_v1 / S17_cf / S17_cf5),
then calib-holdout once: .776 vs .758 for 17M without distillation. Held-out run once (Kaggle
`mayaz-train-heldout-17m-s17cf5`), same code and items as v1-32m M3.6 and 68M K3. Paired bootstrap vs v1-32m.

## Summary

| | calib-holdout | internal test | typed_decisions | non-subjective eval |
|---|---|---|---|---|
| v1-32m | .785 | .7815 | .732 | .737 |
| **17M** | .776 | **.7807** | **.7395** | .728 |
| 68M | .807 | .8133 | .7635 | .809 |

At half the parameters of 32M, the distilled 17M is level with it on the internal test (−0.08 pt, CI ±1.4) and
typed_decisions (+0.75 pt, CI includes 0), and 0.9 pt lower on the non-subjective eval sets.
typed_decisions by type: choice 0.692, noul 0.828, score 0.709.

**Weak spot:** prompt_injections .699 vs .822 (−12.3 pt; n = 73, so 9 items; CI −21.9..−4.1). Jailbreak is close
(.985 vs .992). Callers using 17M as a safety filter should prefer 32M or 68M.

## Per set

| set | n | v1-32m | 17M | gain [95% CI] |
|---|---|---|---|---|
| aegis | 1,928 | 0.772 | 0.782 | +0.010 [-0.007, +0.027] |
| ag_news | 2,000 | 0.357 | 0.330 | -0.028 [-0.048, -0.008] |
| amazon_reviews | 2,000 | 0.503 | 0.488 | -0.015 [-0.037, +0.007] |
| banking77 | 3,076 | 0.819 | 0.814 | -0.005 [-0.016, +0.007] |
| boolq | 2,000 | 0.651 | 0.655 | +0.004 [-0.018, +0.026] |
| clinc150 | 2,000 | 0.748 | 0.724 | -0.024 [-0.043, -0.005] |
| dair_emotion | 2,000 | 0.452 | 0.366 | -0.086 [-0.111, -0.061] |
| dbpedia14 | 2,000 | 0.975 | 0.964 | -0.011 [-0.019, -0.004] |
| go_emotions | 2,000 | 0.529 | 0.498 | -0.031 [-0.052, -0.011] |
| jailbreak | 262 | 0.992 | 0.985 | -0.008 [-0.019, +0.000] |
| massive | 2,000 | 0.753 | 0.741 | -0.012 [-0.027, +0.004] |
| prompt_injections | 73 | 0.822 | 0.699 | -0.123 [-0.219, -0.041] |
| snli | 2,000 | 0.742 | 0.738 | -0.004 [-0.022, +0.015] |
| sst5 | 2,000 | 0.355 | 0.306 | -0.049 [-0.075, -0.023] |
| test | 2,485 | 0.781 | 0.781 | -0.001 [-0.015, +0.013] |
| typed_decisions | 2,000 | 0.732 | 0.740 | +0.008 [-0.010, +0.025] |
| **non-subjective eval, micro** | 17,339 | 0.737 | 0.728 | -0.009 [-0.015, -0.003] |

Shuffled options: 0.01% argmax flips (1 / 7,455).
(`proceed_with_distillation` in the JSON is the 68M decision rule's field and does not apply to this comparison.)
Eval-only non-commercial sets are reported privately and never released.
