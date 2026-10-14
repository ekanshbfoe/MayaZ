---
name: mayaz-eval-gate
description: Run a MayaZ evaluation and decide pass/fail against a frozen baseline with a paired regression gate (bootstrap CI per set, per-source floors, calibration and order-invariance checks). Use whenever a new checkpoint, ONNX variant, recipe or data change has to be compared with V1 or a previous candidate, or when asked "is it better", "did it regress", or "can we ship it".
---

# MayaZ evaluation runner with a regression gate

An evaluation only counts if it is **paired** (same items, same render, same budget) and the **gate is written down before the run**. Heavy runs go to Kaggle (CPU unless a GPU is approved); locally only `--limit`-sized smoke checks.

## Which split decides what

| Split | Used for | Never used for |
|---|---|---|
| `calib_dev.jsonl` | checkpoint/recipe selection, temperature fits, soups | reporting a final number |
| `calib_holdout.jsonl` | one comparison of the **single** selected winner vs baseline | selection, tuning |
| `test.jsonl` + `eval/*.jsonl` | release report (`scripts/evaluate_heldout.py`) | selection |
| V2 dev set (O3, when built) | every V2 decision | — |
| diagnose halves (`mayaz.diag`) | diagnostics, aggregates only | training, tuning, thresholds |
| **sealed halves** (salt `mayaz-v2-sealed-2026-10`) | scored **once**, after V2 is final | anything before that; `mayaz.diag.split.assert_not_sealed` must guard every loader |
| gazelle93 pressure set | aggregate diagnostics, credit `gazelle93` | training, tuning, per-item dumps, raw text in the repo |

Eval-only NC sets (AG News, SST-5, DAIR Emotion, ContractNLI) stay private: their numbers never go into public artifacts.

## Commands

```bash
# predictions + metrics for one checkpoint (Kaggle: scripts/kaggle_stage_train.py heldout [--ckpt-dataset NAME])
python scripts/evaluate_heldout.py --ckpt CKPT --data data/mayaz_v1 --out RUN [--only test typed_decisions]
# score a saved predictions file against an items file
python scripts/score_predictions.py --items data/mayaz_v1/calib_holdout.jsonl --pred RUN/val_predictions.jsonl
# paired comparison with 95% bootstrap CI (10k resamples of item ids)
python scripts/compare_heldout.py --a BASE/heldout --b CAND/heldout --names v1-32m cand --out doc/runs/<name>.json
# V2 candidate selection on calib-dev, then a single calib-holdout look at the winner
python scripts/select_v2.py --preds RUN/preds --baseline v1_baseline --out doc/runs/<name>_selection.json
```

Metrics come from `mayaz.eval.metrics` (accuracy, KL from gold, Brier, ECE, `bucket_of` → {2, 3–5, 6–20, 21+}). Do not reimplement them.

## V2 ratchet (binding for V2 candidates, `doc/rules/v2.md` §4–5; `scripts/ratchet.py`)
Each candidate M_N is compared with the previous best M_{N-1} on identical items. **Baseline = the best recipe's seed mean (engineer decision 2026-10-15).** M_{N-1} is represented by every seed run of its recipe (`best.json` `seeds`). Gate 1 deltas, the JevBench delta and the calib-dev bar are taken against the mean over those runs, and each slice's noise floor is measured from them: max(0.01, sd × √(1 + 1/S)), the spread of one new run around an S-seed mean. A single selected run carries a winner's-curse bias. With one seed the rules reduce to the previous single-run comparison.
PASS needs all of:
1. **Gate 1 (targeted micro-eval):** the targeted failure-mode metric improves; paired bootstrap 95% CI beyond the measured noise floor. Gate 1 sets come from benchmark dev splits or held-out train slices (`data/gate1/`), never diagnose or sealed halves.
2. **Gate 1, other slices:** no other slice worse by more than its noise floor.
3. **Gate 2, JevBench public 231** (setting C, "Self-run on JevBench public items, unofficial"; used for selection, disclosed): accuracy change CI lower bound > −6.5 pt (no-regression for 231 items); noul balanced accuracy, ECE and Brier reported.
4. **Peak RSS < 400 MB** on one CPU thread under `--cpus=0.1 -m 512m`.
5. **Latency p50 and p95 not worse** than M_{N-1} on the fixed bench set at the same input lengths.
6. Order invariance 0 flips; calib-dev accuracy not below M_{N-1} beyond the noise floor.
A FAIL is archived, not deleted (see `mayaz-autoresearch`).

## The gate for non-V2 comparisons (default; restate it in the run log before running, change only with the user)

A candidate **passes** only if all hold:
1. **Primary gain:** paired gain on the deciding sets (`test`, `typed_decisions`) has a 95% CI lower bound > 0, or for a "no regression" change (export, quantization, server) the CI upper bound of the *loss* is < 0.5 pt.
2. **Per-source floor:** no non-subjective source drops by more than max(1.0 pt, its Wilson half-width) (same rule as `select_v2.py`). Subjective sources (`amazon_reviews`, `go_emotions`, `dair_emotion`, `sst5`) are reported, not gated.
3. **Calibration:** ECE ≤ 0.05 per bucket after temperatures (see `mayaz-calibration-fit`); report buckets with n < 50 as "too small".
4. **Order invariance:** the shuffle suite still gives 0 flips (V1 strength; regression = fail).
5. **Priors (L8):** per-type predicted-vs-gold rate report attached; yes-rate within ±5 pt of gold for noul once O2 work lands.
6. **Serving:** for anything shipped, peak RSS ≤ 400 MB under `--cpus=0.1 -m 512m` (see `mayaz-lean-deploy`).

Stop rule for V2 candidates: winner − V1 < +2 pt on calib-holdout → do not promote.

## Output

- `doc/runs/<name>.json` (aggregates only) and one row in the experiment ledger (`mayaz-experiment-tracker`).
- A short table in the reply: set, n, base, cand, gain, CI, PASS/FAIL per criterion, and the overall verdict. A FAIL is reported as a FAIL; never re-run with a different seed or subset to flip it without saying so.
- Watermark anything self-run on outside benchmarks ("Self-run diagnose half, unofficial", "Self-run on JevBench public items, unofficial").
