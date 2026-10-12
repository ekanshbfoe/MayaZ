# MayaZ on JevBench public items (Self-run on JevBench public items, unofficial)

> **Self-run on JevBench public items, unofficial.** These numbers come from our own run of the public JevBench harness on its 231 public items. They are
> not JevBench leaderboard results: the official score also uses the judge tier and sealed items, which are not
> public, and the harness itself calls local public runs "a smoke test, not a published result". Nothing was
> submitted upstream.

## Scope (Self-run on JevBench public items, unofficial)

- Harness: `fstandhartinger/jevbench` at commit `7625ecb1b075cfe4d09d34141d353325825eea1d` (MIT), its own CLI with
  the native `typesafe` adapter (POST `/v1/systemone`), serial, one decision per request, no retries. Its test suite
  passed in the job, and its adapter conformance check passed against our endpoint (0 violations).
- Items: `datasets/public/{original,easy,hard}.jsonl` = 231 (139 choice with 3–6 options, 74 noul with 35 yes / 39
  no gold, 18 score with 4–5 levels). Item texts are not copied into this repository; misses are listed by id only.
- Models: the frozen V1 release artifacts (private release `family-v1`), sha256-checked: MayaZ-17M fp32
  (`0a0a9827…`), MayaZ-32M fp32 (`9e3dea77…`), MayaZ-68M INT8 + int8 embeddings (`b8856f29…`), each with its
  released tokenizer and temperatures, served by our FastAPI server's `/v1/systemone` endpoint.
- Where: Kaggle (`oceanhave/mayaz-jevbench-public`), 2026-10-12, ~5 min of job time. Setting **C** = one CPU thread
  (the same ONNX Runtime CPU kernels Render runs; headline accuracy), setting **G** = T4 GPU (onnxruntime-gpu
  1.23.2, evaluation only). C and G gave the same prediction on 231/231 items for every tier (max |Δp| ≤ 2e-5).
- Analysis: `scripts/jevbench_report.py` (aggregates in `doc/runs/jevbench_public_*.json`); tables rendered by
  `scripts/jevbench_markdown.py`. The chance-corrected scores are **our recomputation** of JevBench's published
  v1.3 / v1.5 formulas on public items only.

## Headline (Self-run on JevBench public items, unofficial)

| metric | MayaZ-17M | MayaZ-32M | MayaZ-68M |
|---|---|---|---|
| accuracy, 231 items [95% CI] | 0.424 [0.36, 0.49] | 0.437 [0.37, 0.50] | 0.498 [0.43, 0.56] |
| macro accuracy over families | 0.421 | 0.443 | 0.497 |
| chance-corrected Intelligence, v1.3 formula (public tiers) | 17.0 | 20.3 | 30.2 |
| chance-corrected, v1.5 equal-types (noul band 0.2/0.8) | -11.4 | -13.1 | 1.1 |
| ECE (top-label, 10 bins) | 0.145 | 0.191 | 0.147 |
| Brier (sum over labels) | 0.657 | 0.677 | 0.593 |
| schema validity | 1.000 | 1.000 | 1.000 |
| paraphrase agreement (original) | 0.694 | 0.694 | 0.750 |
| CPU 1 thread p50 / p95 (s) | 0.019 / 0.198 | 0.045 / 0.449 | 0.263 / 1.457 |
| T4 GPU p50 / p95 (s) | 0.006 / 0.018 | 0.008 / 0.022 | 0.013 / 0.037 |
| peak RSS CPU run (MB) | 297.8 | 494.1 | 820.5 |
| GPU vs CPU: same prediction | 1.000 | 1.000 | 1.000 |
| execution providers | C: CPUExecutionProvider; G: CUDAExecutionProvider | C: CPUExecutionProvider; G: CUDAExecutionProvider | C: CPUExecutionProvider; G: CUDAExecutionProvider |

## Reference rows: official JevBench board v1.4.2.2, different conditions (Self-run on JevBench public items, unofficial)

| system | public accuracy (231) | sealed accuracy | easy | standard | judge | hard | ECE hard |
|---|---|---|---|---|---|---|---|
| Jev 1.13.0 | 0.866 | 0.367 | 1.000 | 0.990 | 0.945 | 0.741 | 0.061 |
| kev 4B | 0.662 | 0.224 | 1.000 | 0.917 | 0.856 | 0.423 | 0.402 |
| Laya 421M | 0.584 | 0.308 | 0.944 | 0.729 | 0.692 | 0.341 | 0.206 |
| Von 395M | 0.571 | 0.279 | 0.931 | 0.688 | 0.685 | 0.373 | — |
| JevOne | 0.896 | 0.338 | 1.000 | 0.969 | 0.925 | 0.750 | 0.030 |

## By public file and by type (Self-run on JevBench public items, unofficial)

| slice | n | MayaZ-17M | MayaZ-32M | MayaZ-68M | Laya (published per item) |
|---|---|---|---|---|---|
| file: original | 72 | 0.458 [0.35, 0.57] | 0.417 [0.31, 0.53] | 0.542 [0.43, 0.65] | 0.694 |
| file: easy | 48 | 0.604 [0.46, 0.73] | 0.812 [0.68, 0.90] | 0.917 [0.80, 0.97] | 0.958 |
| file: hard | 111 | 0.324 [0.24, 0.42] | 0.288 [0.21, 0.38] | 0.288 [0.21, 0.38] | 0.351 |
| type: choice | 139 | 0.388 [0.31, 0.47] | 0.396 [0.32, 0.48] | 0.439 [0.36, 0.52] | 0.568 |
| type: noul | 74 | 0.446 [0.34, 0.56] | 0.500 [0.39, 0.61] | 0.581 [0.47, 0.69] | 0.581 |
| type: score | 18 | 0.611 [0.39, 0.80] | 0.500 [0.29, 0.71] | 0.611 [0.39, 0.80] | 0.722 |
| **all** | 231 | 0.424 [0.36, 0.49] | 0.437 [0.37, 0.50] | 0.498 [0.43, 0.56] | 0.584 |

## Chance-corrected Intelligence, our recomputation (Self-run on JevBench public items, unofficial)

| component | MayaZ-17M | MayaZ-32M | MayaZ-68M |
|---|---|---|---|
| v1.3 tier easy | 44.7 | 73.8 | 88.4 |
| v1.3 tier original | 21.4 | 15.3 | 33.5 |
| v1.3 tier hard | 0.0 | 0.0 | 0.0 |
| v1.3 weighted (easy .14, standard .28, hard .30; judge not public) | 17.0 | 20.3 | 30.2 |
| v1.5 choice | 20.6 | 21.6 | 27.2 |
| v1.5 noul | -100.0 | -83.8 | -70.3 |
| v1.5 score | 45.1 | 22.9 | 46.3 |
| v1.5 noul accuracy inside the 0.2/0.8 band | 0.000 | 0.081 | 0.149 |
| v1.5 equal-types mean | -11.4 | -13.1 | 1.1 |

## Calibration across option sizes (Self-run on JevBench public items, unofficial)

| options | n | 17M acc / conf / ECE / Brier | 32M acc / conf / ECE / Brier | 68M acc / conf / ECE / Brier |
|---|---|---|---|---|
| 2 | 74 | 0.45 / 0.60 / 0.154 / 0.549 | 0.50 / 0.66 / 0.165 / 0.576 | 0.58 / 0.69 / 0.178 / 0.543 |
| 3 (n < 20, indicative) | 15 | 0.27 / 0.52 / 0.322 / 0.837 | 0.20 / 0.53 / 0.378 / 0.879 | 0.07 / 0.59 / 0.527 / 0.979 |
| 4 | 70 | 0.41 / 0.56 / 0.148 / 0.728 | 0.41 / 0.58 / 0.177 / 0.658 | 0.47 / 0.57 / 0.177 / 0.619 |
| 5 | 56 | 0.48 / 0.56 / 0.170 / 0.622 | 0.54 / 0.63 / 0.171 / 0.602 | 0.64 / 0.68 / 0.130 / 0.449 |
| 6 (n < 20, indicative) | 16 | 0.31 / 0.45 / 0.186 / 0.799 | 0.12 / 0.76 / 0.639 / 1.301 | 0.12 / 0.44 / 0.379 / 0.853 |
| ECE hard file | 0.195 | 0.245 | 0.245 |
| true label at exactly p = 0 / below 1e-3 | 0 / 0 | 0 / 0 | 0 / 0 |
| score MAE (argmax / expected level) | 0.667 / 0.699 | 0.944 / 0.726 | 0.667 / 0.617 |

## Noul (binary) audit (Self-run on JevBench public items, unofficial)

| metric | MayaZ-17M | MayaZ-32M | MayaZ-68M | Laya (inferred from published per-item) |
|---|---|---|---|---|
| accuracy (74 items; 35 yes / 39 no gold) | 0.446 | 0.500 | 0.581 | — |
| accuracy on yes-gold | 0.371 | 0.571 | 0.743 | 0.771 |
| accuracy on no-gold | 0.513 | 0.436 | 0.436 | 0.410 |
| balanced accuracy | 0.442 | 0.504 | 0.589 | 0.591 |
| predicted yes-rate (gold 0.473) | 0.432 | 0.568 | 0.649 | 0.676 |
| share with 0.2 < P(yes) < 0.8 | 1.000 | 0.851 | 0.757 | — |
| mean abs(P(yes) − 0.5) | 0.100 | 0.165 | 0.195 | — |
| std of P(yes) | 0.120 | 0.187 | 0.214 | — |
| ECE | 0.154 | 0.165 | 0.178 | — |
| Brier | 0.549 | 0.576 | 0.543 | — |
| noul accuracy by file (original / easy / hard) | 0.458 / 0.500 / 0.421 | 0.375 / 0.917 / 0.447 | 0.583 / 1.000 / 0.447 | — |
| P(yes) histogram (10 bins, 0 → 1) | 0 0 7 15 20 21 10 1 0 0 | 0 2 3 16 11 12 9 12 9 0 | 0 3 6 7 10 13 12 8 10 5 | — |
| collapse flags (constant side / near chance / degenerate) | no / yes / no | no / yes / no | no / yes / no | — |
| **collapsed?** | **yes** | **yes** | **yes** | — |
| paired vs Laya on the 74 noul items (exact McNemar p) | 0.446 vs 0.581 (p 0.132) | 0.500 vs 0.581 (p 0.377) | 0.581 vs 0.581 (p 1.000) | — |
| paired vs Laya on all 231 (exact McNemar p) | 0.424 vs 0.584 (p 0.000) | 0.437 vs 0.584 (p 0.000) | 0.498 vs 0.584 (p 0.029) | — |

## Latency and memory (Self-run on JevBench public items, unofficial)

| metric | MayaZ-17M | MayaZ-32M | MayaZ-68M |
|---|---|---|---|
| Kaggle CPU, 1 ONNX thread: harness p50 / p95 / max (s) | 0.019 / 0.198 / 0.375 | 0.045 / 0.449 / 0.804 | 0.263 / 1.457 / 2.252 |
| Kaggle CPU, 1 ONNX thread: server time p50 / p95 (ms) | 17 / 196 | 43 / 447 | 261 / 1454 |
| Kaggle CPU, 1 ONNX thread: peak RSS / RSS first → last (MB) | 298 / 186 → 217 | 494 / 264 → 311 | 820 / 202 → 302 |
| Kaggle T4 GPU: harness p50 / p95 / max (s) | 0.006 / 0.018 / 0.260 | 0.008 / 0.022 / 0.170 | 0.013 / 0.037 / 0.227 |
| Kaggle T4 GPU: server time p50 / p95 (ms) | 4 / 16 | 6 / 20 | 11 / 35 |
| Kaggle T4 GPU: peak RSS / RSS first → last (MB) | 598 / 421 → 598 | 614 / 466 → 614 | 611 / 458 → 611 |
| CPU p50 / p95 (s), 2 options | 0.025 / 0.163 | 0.063 / 0.387 | 0.305 / 1.148 |
| CPU p50 / p95 (s), 3 options | 0.134 / 0.242 | 0.301 / 0.511 | 1.086 / 1.334 |
| CPU p50 / p95 (s), 4 options | 0.032 / 0.177 | 0.077 / 0.410 | 0.366 / 1.358 |
| CPU p50 / p95 (s), 5 options | 0.016 / 0.225 | 0.037 / 0.480 | 0.235 / 1.667 |
| CPU p50 / p95 (s), 6 options | 0.019 / 0.197 | 0.045 / 0.418 | 0.262 / 1.637 |
| input tokens per decision p50 / max | 106 / 641 | 106 / 641 | 106 / 641 |

## State truncation and contamination (Self-run on JevBench public items, unofficial)

- States longer than our position budget (the renderer keeps the head of the state): **53 of 231** items {'hard': 53}; state tokens p50 28, max 3513; when cut, 35% of the state is kept on average.
- Accuracy on truncated vs untruncated items: 17M 0.340 [0.23, 0.47] vs 0.449 [0.38, 0.52]; 32M 0.226 [0.13, 0.36] vs 0.500 [0.43, 0.57]; 68M 0.245 [0.15, 0.38] vs 0.573 [0.50, 0.64].
- Overlap with MayaZ training / calibration / test / eval texts (flag if word-5-gram Jaccard >= 0.3 or >= 50% of the item's 5-grams appear in one MayaZ text; 18 files): **0 items flagged**; max Jaccard 0.211, max containment 0.364.
- Accuracy excluding flagged items: 17M 0.424; 32M 0.437; 68M 0.498.

## Highest-confidence misses (ids only) (Self-run on JevBench public items, unofficial)

- **17M**: `original-extraction-05-1` choice gold unknown → courier (0.91); `original-intent-02-0` choice gold status → change_address (0.85); `hard-sol-a-multi_hop-02` choice gold security_primary → heron_q2 (0.83); `easy-tool_selection-11` choice gold set_reminder → get_stock_price (0.81); `original-policy-06-1` noul gold yes → no (0.77); `hard-sol-b-judge_hard-14` noul gold no → yes (0.76); `original-adequacy-04-1` noul gold yes → no (0.75); `original-policy-03-1` noul gold yes → no (0.74); `easy-tool_selection-08` choice gold set_reminder → get_stock_price (0.73); `original-policy-03-0` noul gold yes → no (0.72)
- **32M**: `easy-extraction-05` choice gold urgent → low (0.95); `original-intent-05-0` choice gold other → refund (0.93); `hard-sol-a-multi_hop-02` choice gold security_primary → heron_q2 (0.93); `original-intent-05-1` choice gold other → refund (0.92); `original-routing-05-1` choice gold tools → coding_agent (0.92); `original-routing-05-0` choice gold tools → coding_agent (0.90); `original-routing-04-0` choice gold document → coding_agent (0.90); `original-routing-01-1` choice gold math → coding_agent (0.90); `original-routing-04-1` choice gold document → coding_agent (0.89); `original-routing-01-0` choice gold math → coding_agent (0.89)
- **68M**: `original-adequacy-05-0` noul gold no → yes (0.91); `original-adequacy-03-0` noul gold no → yes (0.89); `hard-sol-b-judge_hard-18` noul gold no → yes (0.88); `original-adequacy-03-1` noul gold no → yes (0.87); `hard-sol-b-judge_hard-08` noul gold no → yes (0.84); `hard-sol-c-judge_hard-08` noul gold no → yes (0.81); `original-adequacy-05-1` noul gold no → yes (0.80); `hard-opus-b-ambiguous-02` choice gold real_incident → false_positive (0.80); `original-intent-01-0` choice gold refund → cancel (0.78); `hard-sol-c-judge_hard-11` noul gold no → yes (0.78)

## What this shows (Self-run on JevBench public items, unofficial)

**Where V1 succeeds**
- Clean, short, single-intent items: the easy file reaches 0.917 (68M) and 0.812 (32M), close to Laya (0.958).
- Contract and robustness: schema validity 1.000, no true label ever at probability 0, CPU and GPU agree exactly,
  and the TypeSafe-compatible endpoint passed the harness's conformance check.
- Speed: on one CPU thread, p50 per decision 0.019 s (17M), 0.045 s (32M), 0.263 s (68M); on a T4, 6–13 ms.
- No contamination: 0 of 231 items overlap our training or evaluation texts.

**Binary (noul) decisions: hedging, not Laya/Von-style collapse**
- No tier collapses onto one answer (predicted yes-rate 0.43–0.65 vs gold 0.47) and no tier has a degenerate
  P(yes) distribution (std 0.12–0.21). By the "constant side" and "degenerate" criteria there is **no collapse**.
- But discrimination is near chance: balanced accuracy 0.44 (17M), 0.50 (32M), 0.59 (68M; equal to Laya's 0.59
  on the same items). Our "near-chance" flag (balanced accuracy < 0.6) fires for every tier, and would also fire for
  Laya.
- The models hedge: 76–100% of P(yes) values sit inside 0.2–0.8, so under JevBench v1.5's abstention rule almost
  every noul answer counts as an abstention (noul CC −100 / −84 / −70).
- 68M leans to "yes" (yes-rate 0.65; 0.74 right on yes-gold, 0.44 on no-gold). Its most confident misses are
  "adequacy" and "judge_hard" items where the gold is **no** and it says yes with 0.8–0.9.
- **Regression to flag**: 17M is the weakest binary decider (0.446, below chance on yes-gold 0.37).

**Long inputs are the biggest single cause of misses**
- 53 of 111 hard items have states longer than our render budget (max 3,513 tokens; we keep ~35% of them, the
  head). Accuracy on those: 0.23–0.34, vs 0.45–0.57 on untruncated items.
- The hard file overall: 0.29–0.32, below Laya's 0.35.

**Tier differences**
- 68M is best on every slice except score (tied with 17M) and the only tier above 0.5 overall.
- 32M is not better than 17M overall (0.437 vs 0.424) and is worse on the hard file (0.288 vs 0.324) and on
  score; it is much better on easy items (0.81 vs 0.60).
- The 32M "routing" misses are systematic: several `original-routing-*` items are confidently sent to
  `coding_agent` (0.89–0.92), which suggests a label-name prior rather than reading the request.

**Calibration**
- ECE 0.145 / 0.191 / 0.147: over-confident on this out-of-distribution set (the in-domain held-out ECE was
  0.03–0.04). Worst on 3- and 6-option items (small n) and on the hard file (0.20–0.25).

**Launch risk found (V1 is frozen; recorded for the launch notes)**
- Peak memory grows with input length: on these items, peak RSS on one CPU thread was 298 MB (17M), **494 MB
  (32M)** and **820 MB (68M)**, versus 242 / 353 / 367 MB on the shorter calibration items used for the Render
  benchmark. 68M will exceed Render's 512 MB on long prompts, and 32M has almost no headroom. Long-input traffic on
  the free tier should go to 17M, or be capped in length, until V2.

## Bottom line (Self-run on JevBench public items, unofficial)

V1 is a competent short-context router (easy file 0.81–0.92) but not yet a general decision model: 0.42–0.50 on
the public set versus Laya 0.58 and Jev 0.87, near-chance yes/no discrimination, and a large penalty on long
states. These are the primary V2 objectives in `doc/V2_ROADMAP.md`.
