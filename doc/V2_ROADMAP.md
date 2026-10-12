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

Pending: the adversarial/noise and ambiguity/out-of-domain tests. The plan was proposed to the project lead on
2026-10-12; results will be logged here.
