# V2 iteration speed (2026-10-14)

## Where the time went (g1/g2, measured from the kernel logs)

| Stage | g2 (5 candidates) | Note |
|---|---|---|
| Train kernel: setup, tests, smoke | ~2 min | |
| Train kernel: candidates | 55 min | one after another on **one** T4; the second T4 was idle |
| Push / queue / download of the gate kernel | ~5-10 min | second kernel, second queue |
| Gate kernel (CPU) | 23 min | 3.7 min per candidate: Gate 1 (10.4k items, 4 workers) 196 s + JevBench 22 s |
| Local judge | ~30 s per candidate | immutable ratchet, paired group bootstrap n=500 |
| **Total** | **~90 min** | ~1 GPU-h of quota |

## What changed (no change to what is measured)

Fused generation kernel (`kaggle/v2gen/run_v2gen.py`, `scripts/kaggle_stage_v2gen.py`):

1. **One trainer process per GPU.** Candidates are dealt round-robin to both T4s. Kaggle bills session time, so this halves both wall-clock time and GPU quota.
2. **Gating inside the training kernel.** Each candidate is gated as soon as its `train_summary.json` appears, while the next candidates train. The gating uses the same immutable `v2diag_evaluate.py` (ONNX Runtime CPU, one thread per worker), `jevbench_run.py` (setting C) and `ratchet.py`. M_{N-1}'s Gate 1 predictions, JevBench run and noise floor ship in `best/` of the code dataset. This removes the second kernel, its queue and the uploads.
3. The judge reuses the kernel's ratchet JSONs (`--ratchet-dir`), only when their `against` id equals the current best.

**Rigor check.** The in-kernel ratchet command, run on the staged `best/` folder, reproduced the local ratchet output exactly: the same CIs, deltas, per-criterion statuses and verdict. Gate 1 with `--limit` is rejected by the immutable ratchet, which refuses missing predictions, so no partial gate can pass. Evaluator hashes are unchanged (`tests/test_immutable.py`).

**Expected time for a generation of 4 candidates:**

| Stage | Time |
|---|---|
| Setup | ~3 min |
| Training: 2 rounds × ~11-12 min | ~24 min |
| Gate of the last pair after training | ~4-7 min |

That is **~30-35 min end to end, against ~90 min before**, and **~0.55 GPU-h against ~1 GPU-h**. Use even generation sizes (2, 4, 6) to keep both GPUs busy. `gpu_util.csv` records whether one T4 can take two trainers at once (17M is small), which would halve the training time again.

## Not done (would change the measurement)

- **Gate 1 on a subsample, or early stopping of training on a partial calib-dev signal.** Either weakens the ratchet's power, or adds a selection step on calib-dev.
- **ONNX on the CUDA execution provider for Gate 1.** Its numerics differ from the shipped CPU path, while M0's predictions were made on CPU.
- **A faster re-implementation of the bootstrap.** `gate1.py` and `ratchet.py` are hash-locked evaluators.

## Google Colab as a second lane

| | Kaggle (current) | Colab free |
|---|---|---|
| GPU | 2 × T4, 30 h/week quota, visible | 1 × T4 when available, undisclosed dynamic limits |
| Unattended runs | yes (CLI push, CLI download) | no official headless API: someone must open the notebook in a browser and keep the session; ~90 min idle disconnect |
| Throughput per session | 2 candidates at a time | 1 candidate at a time |
| Cost | $0 | $0 (Pro/Pro+ / compute units cost money and are outside the $0 budget) |
| Data | private Kaggle datasets | private Google Drive of the user (training data and Gate 1 suites only; never the non-commercial eval sets, the gazelle93 set or the sealed halves) |

**Verdict.** As a lane parallel to Kaggle, Colab adds at most one T4, and every run needs a person to click through. Kaggle's own second GPU, now in use, gives more and needs no one.

Colab is worth adding in one case: when this Kaggle account's weekly quota runs out. A separate platform counts as an "alternate GPU account" under the user's directive, and Kaggle allows only one account per person. The cost is a manual "Run all" for each generation. A notebook would pull code and data from a private source and write `gen/` with the same layout, so the judge works unchanged.

## The calib-dev bar (resolved 2026-10-14)

M0's calib-dev accuracy (.785) is the score that **won a selection on calib-dev** among S17_v1 / S17_cf / S17_cf5 (.768 / .765 / .785). Its calib-holdout accuracy is .776. Candidates are compared with a selected maximum, so the bar is biased upward by roughly 1 pt. Engineer decision: the baseline is M0's calib-holdout .776 (`research/v2-17m/best.json` `calib_dev_bar`), from g3 on.
