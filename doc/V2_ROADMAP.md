# MayaZ V2 roadmap

Branch: `v2-research` (V1 on `main` is frozen for the public launch; nothing here changes V1 code or models).
Sources: `doc/EVAL_JEVBENCH_PUBLIC.md` (Self-run on JevBench public items, unofficial), the V1 held-out reports
(`doc/EVAL_REPORT_v1.md`, `doc/EVAL_REPORT_17m.md`, `doc/EVAL_REPORT_68m.md`) and the edge-case tests below.

## Where V1 stands

| | 17M | 32M | 68M | reference |
|---|---|---|---|---|
| internal held-out test | .781 | .782 | .813 | — |
| typed-decisions benchmark | .740 | .732 | .764 | target .77 |
| JevBench public 231 (self-run, unofficial) | .424 | .437 | .498 | Laya .584, Jev .866 |
| JevBench public, easy file | .604 | .812 | .917 | Laya .958 |
| JevBench public, hard file | .324 | .288 | .288 | Laya .351 |
| JevBench noul balanced accuracy | .442 | .504 | .589 | Laya .591 |

V1 is strong on the distribution it was trained on and on short, clean, single-intent requests. It is weak on long
inputs, on yes/no judgements that need reasoning over the state, and on data unlike its training mix.

## Primary V2 objectives (from the JevBench findings)

### O1. Longer context: stop truncating long prompts

**Finding.** 53 of the 111 hard items have states longer than the render budget (max 3,513 tokens; V1 keeps the
first ~35%). Accuracy on them is 0.23–0.34, against 0.45–0.57 on untruncated items. Peak memory also grows with
input length: 494 MB for 32M and 820 MB for 68M on these items.

**Actions**
1. Raise the position budget from 512 to 2,048, then 4,096. Ettin's backbones support 8k, but V1 trained only up to 512.
2. Train with long-state items. Sources: long policy, long tickets, multi-document contexts, and synthetic padding with distractor text.
3. When a state still exceeds the budget, use a head + tail (or retrieval) window instead of a head-only cut.
4. Re-measure peak RSS against input length under the 512 MB cap. Pick a per-tier maximum input length that fits Render free, and enforce it in the server with a clear 413 error.

**Exit criteria**
- The truncated-item gap on the JevBench hard file shrinks to under 5 pt.
- Peak RSS stays under 400 MB at the tier's maximum input length.

### O2. Fix yes/no hedging with contrastive training

**Finding.** No tier collapses onto one answer, but binary discrimination is near chance (balanced accuracy
0.44–0.59). 76–100% of P(yes) values fall inside 0.2–0.8. 68M leans towards "yes", with confident misses on
"adequacy" and "judge_hard" items whose gold answer is no. 17M is the weakest binary decider.

**Actions**
1. Build contrastive noul pairs: the same state and question with a minimal edit that flips the answer (a missing receipt, a date out of window, a prohibition added). Use the V2.6 minimal-pair tooling (`scripts/gen_pairs.py`, verifier filter, leakage filter). The generated V2.6 pairs are already staged (`data/mayaz_v2_work/gen`, verify job ready).
2. Balance yes/no gold within each family, and add "policy with unmet condition → no" templates. 68M's errors show it treats "most conditions met" as yes.
3. Train with a margin term on binary items, still soft-CE only: targets sharpen to ≥ 0.85 on the gold side when the pair evidence is clear.
4. Fit the noul temperature on balanced data, and report the abstention-band rate.

**Exit criteria**
- Noul balanced accuracy ≥ 0.70 on a clean dev set.
- Less than 40% of P(yes) inside 0.2–0.8.
- The yes-rate within ±5 pt of gold.

### O3. A clean, custom dev set

**Finding.** V1 was selected on calib splits drawn from its own training sources. The public JevBench items (no
overlap with our data: 0 flagged) show a large out-of-distribution gap: in-domain .78 against JevBench .42–.50.
JevBench items cannot be used for development without disclosure, and we will not train on them.

**Actions**
1. Write a MayaZ dev set of about 600 items, never used for training.
   - Balanced types: choice, noul and score.
   - Option counts from 2 to 64.
   - Long and short states.
   - Families matching real product use: routing, tool choice, policy/eligibility, triage, extraction, safety.
   - Authored and reviewed, with a rubric and a gold label per item.
   - Paraphrase groups, to measure consistency.
2. Split it into dev (selection) and a sealed holdout (opened once per release).
3. Add the edge-case suites below as standing regression tests.
4. Licensing: original items under MIT. No item text from eval-only non-commercial sets.

**Exit criteria**
- Every V2 decision (data, recipe, checkpoint) is selected on this dev set.
- The holdout is reported once.

## Secondary V2 items carried over from V1

- typed-decisions benchmark: every tier is below the 0.77 target (best: 68M at .764).
- Per-bucket ECE above 0.05 in some buckets for every tier.
- 4-bit embeddings (embed4) fail the parity gate on every tier. int8 embeddings (embed8) are the working option.
- Distilling 68M into 32M did not hold up on holdout. Distilling into 17M did (+1.8 pt). Revisit with longer contexts and the new dev set.

## Known V1 limitations and V2 action items from the edge-case tests

Source: `doc/V2_DIAGNOSTICS.md` (Self-run diagnose half, unofficial; run 2026-10-13 on Kaggle CPU, 22,966 items
per model). Each benchmark's sealed half is untouched and is the V2 acceptance set (hashes in that report).

| # | V1 limitation (evidence) | V2 action | Objective |
|---|---|---|---|
| L1 | **Yes/no answers ignore the evidence.** PAWS: says yes 87–96% vs 44.5% gold; balanced accuracy 0.50–0.53. Multi-label "does X apply?": 17M / 68M say yes 2–4% vs 40% gold. | Contrastive yes/no pairs from the **train** splits of PAWS / PAWS-X and similar: minimal pairs that differ only in order or a single key word. Balance the yes rate within each question template. Add a gate on PAWS and the multi-label balanced accuracy (≥ 0.70) to the dev set. | O2 |
| L2 | **Negation.** CondaQA accuracy is 0.38–0.45, and only 8–10% of questions are right under every edit. 17M rarely says "don't know". | CondaQA **train** split, plus negation edits of V1 yes/no items with flipped labels, plus a "don't know" class kept in training. Gate: answers stay consistent across a question's edits. | O2 |
| L3 | **Truncated long documents.** 98% of ContractNLI contracts are cut. Accuracy is ~0.7 when read in full and ~0.4 when less than half is read. Contradiction recall ≈ 0. | Context budget raised to 2k–4k tokens (O1), plus retrieval of the relevant passage for longer inputs. Fix the long-input memory peaks (32M 494 MB, 68M 820 MB) before any free-tier launch of long inputs. ContractNLI stays private evaluation only (NC licence). | O1 |
| L4 | **Accuracy falls as the option list grows.** 68M: 0.93 at K = 2, 0.60 at K = 64, 0.44 at K = 256. Near distractors cost 9–20 points. K = 256 takes 6.3 s median on 68M. Finance topics score 0.19–0.23. | Hard-negative training with near distractors, sourced from V1-licensed data, **not** the pressure set (no training on it). Cheaper tournament (prune with 17M, decide with 68M). | O2 / O3 |
| L5 | **Forced fit on unrelated text.** 50–64% of answers have confidence ≥ 0.5 on unrelated input. "None of these" is picked only 43–57% of the time. Max-probability AUROC is 0.74–0.80. | Train with unrelated and junk states whose target is a uniform distribution or an explicit "none" option. Report an abstain operating point on the dev set. Do not tune it on any diagnose or sealed half. | O3 |
| L6 | **Noise brittleness without a confidence drop.** Worst case costs 5–8 points with 20–23% of answers flipped. Confidence on wrong answers stays at ~0.6. | Seeded typo / slang / grammar augmentation of the V1 training items (the same generators as `mayaz.diag.perturb`, with a different seed). Gate: flip rate under combined noise ≤ 10%. | O3 |
| L7 | **Prompt-injection recall.** With V1 wording, 50–68% of injections are caught (benign text passes 95–100%). Answers change in 10–27% of cases when the question is reworded. | Several question wordings per training item, and an injection-specific hard set from licensed sources. Gate: consistency under rewording. The sample is small (49 groups), so the sealed half decides. | O3 |
| L8 | **Size does not fix the priors.** Model rankings follow each model's answer prior (yes default, "not mentioned" default), not its size. | Per-type prior audit (predicted rate vs gold rate) as a standing dev-set report for every V2 checkpoint. | O3 |
| — | **Strength to keep: option order has no effect.** 0 of 3,000 answers changed under reordering, probability shift 0. | Keep the parallel option layout and keep the order suite as a regression test. | — |

Launch risk carried into V2: latency on Render's free tier (0.1 vCPU) is roughly 10× the Kaggle one-thread
numbers (68M median 672 ms, p95 2.6 s on Kaggle), and long inputs exceed 512 MB on 68M.
Rules for V2 data: no training or tuning on the pressure set, on any diagnose half or on any sealed half. Use the
train splits only. The sealed halves are scored once, after V2 is final.
