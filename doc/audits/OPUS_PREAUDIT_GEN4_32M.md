# Opus pre-audit: 32M Generation 4 (g32-4, intentB) before any training GPU

Independent, read-only pre-audit, 2026-11-04, of the Gen 4 pre-registration (`research/v2-32m/generations/g32-4.amend.json`,
`g32-4a.json`, `g32-4b.json`, all **untracked**), the teacher gates (`research/v2-32m/teachers/intent_gate.json` v1,
`intent_gate_v2.json` v2), their readings (`doc/runs/teachers_32m_intent_pilot.json`, `..._v2.json`), the code
(`src/mayaz/teachers/letters.py`, `scripts/teacher32_gate.py`, `scripts/build_intent_soft.py`,
`scripts/build_intent_soft_mix.py`, `kaggle/teacher32/score.py`, `src/mayaz/train/distil.py`, the judge's family
exclusion in `scripts/v2_judge_generation.py`) and the data (`data/mayaz_v2_32m/train_r12_intentB.jsonl` + report,
`intent_soft/{block,fold,fold2}.jsonl`, the raw teacher readings `runs/teacher32/*`). "Verified" = recomputed here
(`nice -n 15`, JSON / numpy only, no GPU, no Kaggle). Three single test files run: `tests/teachers/test_letters.py` (7),
`tests/eval/test_teacher32_gate.py` (3), `tests/data/test_build_intent_soft.py` (1), all pass. No item text is quoted.

## Verdict: CLEAR WITH FIXES

The data are exactly what the amendment says and are clean; the code maps letters back to options correctly and the
training file is reproduced bit-for-bit from the raw teacher readings; the training config is the incumbent's with only
the intended keys changed. Nothing in the artifacts would corrupt a training run.

Two things must change before dispatch. First, **the judge will not compute the score the amendment pre-registers**
(P4-1). Second, **the partition draws conclusions about "teacher-blend targets" that this generation can't identify**,
because the block's targets are close to hard (P4-2). Both fixes are wording or record changes (no new data). P4-5 and
P4-6 are also required, and they are procedural. Gate v2 is a mixed case: two of its three changes fix real
measurement errors, and the threshold and attractor relaxations are post-hoc goalpost moves (P4-3). It is acceptable
**only because** arm B's targets barely depend on the teacher. It is not acceptable as the gate for a Gen 5 relabel of
r9.

Required before push: P4-1, P4-2 (partition wording), P4-5, P4-6. Recommended: P4-3 record sentence, P4-4, P4-7,
P4-8.

## Findings

### P4-1 (high; blocks dispatch until fixed, wording or judge): the judge will score 4 families, but the amendment pre-registers 3

- `g32-4.amend.json:76` (`selection_rule.multi_hop`) copies Gen 3's text: "multi_hop_long leaves the selection score for
  both sides". The promotion rule and the baseline (.6806, seeds .7014/.6632/.6840/.6736, threshold about .697) and the
  `proxy_A_mean` prediction (.67-.70, expected .684) are all 3-family numbers.
- The judge drops a family only when the baseline's or a recipe's data report lists the matching block:
  `excluded_families` (`scripts/v2_judge_generation.py:516-519`), called at `:923` over `train_report(...)["blocks"]`
  (`:353`, read from `by_block`). The mapping is `{multi_hop_long: musique32}` (`src/mayaz/tiers.py:34`). The baseline
  file r9 has no musique32 (its `by_block`: base, applies, noise, ood, injection, helpsteer2, wanli, needle, paws). The
  Gen 4 report `data/mayaz_v2_32m/report_train_r12_intentB.json` has **no `by_block` key at all**, so its blocks are `[]`.
  So `exclude == []` and `selection_a` returns the stored 4-family `proxy_score_a` (`:527-528`) for both sides.
- Effect: the judge's baseline is the 4-family mean .5956 (seeds .6066/.5789/.5956/.6011; about .608 at the baseline SD).
  The amendment's predictions are then scored against a number roughly 8 pt lower than the one they were written for, and
  the record will contradict its own `selection_rule`. Under B10 this is the correct rule, because neither side trains
  musique32. The amendment text is what's wrong.
- Fix (choose one, before the commit of P4-6):
  (a) recommended, no code change: restate `selection_rule.promotion` and `multi_hop` for Gen 4 as the 4-family half-A
  score (B10: no side trains musique32). Use baseline .5956 with those seeds and threshold = .5956 + 2 x pooled SD / 2.
  Rewrite `predictions.proxy_A_mean` on that scale (for example .585-.610, expected .597). Keep the 3-family number
  report-only for continuity with Gen 2 and Gen 3.
  (b) add a pre-registered exclusion key that `apply_amendment` (`:763`) and `judge_recipes` read, with a test. This is a
  code change to the immutable judge path, so it is not recommended for a one-change generation.

### P4-2 (high, interpretation; partition wording required): the block is a near-hard intent dose, so "teacher-blend targets are safe" is not identifiable

Verified (scratch scripts `rebuild.py`, `chk.py` in the session scratchpad):
- Block p(gold): .991 before and **.949** after (5/25/50/75 % quantiles .760/.953/.981/.991). Mean TV to the original
  targets by bucket: 2 .020, 3-5 .036, 6-20 .062, 21+ .079. All match the amendment.
- The amendment's comparison point (r9 teacher choice items, .72) understates the gap. The block uses the **same three
  templates** as r9's own base intent items (`template` and question string identical, 4,000 of 4,000). r9 trains those
  13,165 base items much softer: p(gold) banking77 .703 (teacher) / .538 (teacher_gold_mix), clinc150 .593 / .562,
  massive .597 / .547.
- Why the targets are sharp: `kd_target` (`src/mayaz/train/distil.py:17-24`) is the r9 formula, but its anchor is
  different. In r9 the anchor `t_v1` is the V1 soft target. Here it is the gold_v2-smoothed target at .99
  (`letters.py:206-207` passes `item["target"]`). The teacher term at tau 2.0 has mean p(gold) .894. So
  `.5 x .99 + .5 x .89` lands at about .95 by construction. Tau 2.0 was also tuned for small-model logits, not for
  LLM letter log-probs.
- Consequence: Gen 4 is 4,000 of Gen 2's intent32 lines (verified verbatim, P4-10), retargeted by 2-8 % TV. That is the
  G3-2 adequacy32 pattern: the same template trained at about .95 where the base trains at .55-.70. Fable named that
  pattern as a probable cost driver. The partition reads outcomes as statements about the label recipe:
  - (b) "teacher-blend targets are safe on a covered layout; Generation 5 = the teacher ensemble relabelling r9's items".
    A null result is just as well explained by "4k near-hard intent items are a small enough dose". It says nothing about
    what a relabel of r9 would do. Running these teachers over r9 under this rule would also **sharpen** r9's soft intent
    targets, since teacher p(gold) at tau 2 is about .89 against r9's .55-.70 targets, which is the opposite of the soft
    lever Fable recommended.
  - (c) / `refuting_pattern` "the label recipe is not the lever for intent". A near-hard recipe can't refute a soft-label
    hypothesis.
- The amendment is honest about the sharpness in `target_softness_report_only.reading` (it says "only modestly softer"
  and calls promotion "not expected"). It does not carry that into the partition.
- Fix (required, wording): reword (b) as "4k near-hard teacher-blend intent items (TV .02-.08 from hard) cost no Gate 1
  floor at this dose". Make Gen 5 need its own pre-registration with a target-softness prediction, not follow
  automatically from (b). Reword (c) / `refuting_pattern` as "a 4k intent dose with near-hard targets drives junk
  confidence: no further intent block at any label recipe that keeps p(gold) >= .9". Optional, if the engineer wants
  label type identified: add a 4-run hard control on the same 4,000 lines (the r10 lines verbatim; about 2.2 GPU h).
  With a TV of .02-.08 the expected contrast is small, so the control mainly measures dose. It is not recommended unless
  a softer recipe is also tested.

### P4-3 (medium, pre-registration integrity): gate v2 is partly a correction and partly a goalpost move; it is acceptable only because arm B barely depends on the teacher

Timing, verified: v1 was committed at 23:01:55 IST (`a9dd4b8`). The v1 fold runs started 17:35 UTC (23:05 IST) and the
v1 STOP was committed at 23:13:52 (`e60345b`). The v2 code and pre-registration were committed at 00:45:29 / 00:45:49 IST
(`a240066`, `50fc198`, `320d1f5`, `c9ed450`; reflog agrees; on `origin/v2-research`). The first fold2 GPU sample is
19:19:25 UTC (00:49:25 IST), 3.6 min after `c9ed450`. The result was committed at 01:04:07 IST (`affc903`) and the block
runs started 19:38 UTC (01:08 IST), after the decision. fold2 was taken by a deterministic salted rank (the next 200
groups per source; `build_intent_soft.py:43-47`) and was not chosen by results. So v2 was fixed before fold2's readings.

It was, however, written after the fold readings, and it records itself as passing them (`development_reading_on_fold_seen`).
Plainly:
- **Legitimate corrections.**
  - Content-free calibration. Identical-option prompts are degenerate, and the v1 evidence shows that subtracting them
    raised flip (.045 to .072 qwen, .078 to .092 mistral).
  - The v1 position spread confounded letter with K. Late letters only exist at K >= 6, where accuracy is .91 against
    .985 at K = 2.
  - Dropping the LOO residual follows once calibration goes.
- **Goalpost moves.**
  - The position threshold went from .03 to .05 while the dev readings were .014 / .022.
  - The attractor got **two** relaxations at once: `attractor_min_count` 5 and the shared-family exemption. On fold2 the
    count rule alone clears it (top-label counts 3 / 4), so the sharing argument was never actually tested.
  - The 21+ bucket, the worst one (acc .895 for both teachers on fold2), is silently unchecked: 19 items x 4 shifts falls
    under `position_min_reads` 100 per half (`letters.py:218-227`, GATE_V2 `:37`).
  - The early/late half split averages away a first-letter effect. Per-letter accuracy at A is .93-.95 and at B .96-.98
    on both folds.
  - "Shared errors = source ambiguity" is asserted and not checked. Two instruction-tuned LLMs can share a bias.
- **Under v1 rules fold2 would have stopped again.** Position spread is .052 / .034 against .03, and attractor share is
  .130 / .129 against .10 with 23 / 31 errors (`report_only_v1` in `teachers_32m_intent_pilot_v2.json`). The teachers
  did not get better. The rules changed. fold2 guards against a lucky fold. It does not guard against rules tuned on the
  seen fold.
- Asymmetry, conservative: v2 keeps `raw_tv`, a content-free statistic it calls degenerate, as a pure-eligibility check.
  That check can only block arm A. It doesn't change the decision, because sharp share fails on its own (.71 / .68).
- Why it is acceptable here: in arm B the teacher can move at most 2-8 % of mass, gold stays on top by margin .15, and
  60 items fall back to gold (P4-2). A biased-but-usable teacher barely changes the targets, so the gate decision is
  low-stakes for Gen 4.
- Fix:
  (1) Add one sentence to `g32-4.amend.json` `teacher_gate`: "under the v1 rules fold2 also fails (position spread
  .052 / .034, attractor .130 / .129); usability rests on the v2 rule change, accepted because arm B targets move by TV
  <= .08".
  (2) For any Gen 5 relabel of r9, where teacher mass matters, pre-register a gate v3 **before** looking at any r9
  readings. It should fix the position threshold from a power calculation, cover 21+ (pool it or lower `min_reads`),
  read letter A on its own, and add an attractor ambiguity audit on the actual items.

### P4-4 (low-medium, spec gap): which tau the "teacher > .8 against gold" rule uses is not pre-registered

- The legacy blend uses tau 2.0 on z_ens (`letters.py:23`, `:206-207`; `distil.py:19`), as both gates pre-register.
  Verified.
- The against-gold rule and arm A use the **fitted ensemble tau 1.3197** passed by the builder
  (`build_intent_soft_mix.py:84` gives `letters.target` `p = softmax(z / tau)` at `:197-198`). Neither gate's text
  names a tau for this rule. Counts on the block: **27** at tau 2.0, **60** at 1.32 (as used and recorded), **80** at 1.0.
  The calibrated tau is the defensible reading of "p > .8", and v1's ensemble text implies it, but the rule should say so.
- `meta.teacher32.tau` = 1.32 on every line (`build_intent_soft_mix.py:47`) is the rule tau, not the blend tau. The
  block lines carry no `meta.kd`, unlike r9's KD items.
- Fix: amendment `added_block.rule` should read "teacher argmax != gold with softmax(z_ens / 1.32) max > .8 (fold2 fitted
  tau): 60 items". Optionally record `{"blend_tau": 2.0, "rule_tau": 1.32}` in the report. No rebuild is needed.

### P4-5 (medium; required with P4-1): the data report has no `by_block`, so the record's block list and Fable Q5's split are wrong

- `report_train_r12_intentB.json` (all three copies are identical: `data/mayaz_v2_32m/`, `doc/runs/`,
  `data/kaggle/v2_32m_data/`) has no `by_block`. The judge's `train.blocks` will be `[]`, and `proxy_split`
  (`v2_judge_generation.py:535-548`) then puts **no** source "in training". Not even the V1 base sources count, because
  `"base"` is not in the list. The record also shows an empty block list for a 61,388-item file.
- Fix: add `by_block` = r9's nine blocks with their counts plus `intent_soft: 4000`. Also add the base `sha256` and
  `teacher_targets: 29980`. Update all three copies. The train sha is unchanged. Because the Kaggle copy is the kernel's
  locator marker, publish the data version and wait until that version number is Ready before pushing (stale-mount rule).
  With musique32 still absent, P4-1's family set is unchanged by this fix.

### P4-6 (medium, procedural; required): pre-registration not committed; Fable Gen 3's recommendation not addressed

- `git status`: `g32-4.amend.json`, `g32-4a.json`, `g32-4b.json` and `doc/runs/report_train_r12_intentB.json` are
  untracked, and `opus_preaudit.verdict` is "pending". The judge's `record_times` reads the amendment's add-commit time
  (`:740-741`). Commit everything (after P4-1, P4-2, P4-4, P4-5) **at least 10 min before** the first push, and record the
  push time (Fable G3-8; Gen 3's margin was 3 min 47 s). Gen 3 also committed a merged `g32-3.json`. Its Gen 4 equivalent
  is missing. The judge does not need it (`baseline_cand` finds cids in `g32-4a/b.json`), but add it for parity.
- The amendment does not cite `doc/audits/FABLE_AUDIT_GEN3_32M.md`. That audit recommended Gen 4 = r9 + musique32 to
  settle Gen 3's partition (d) (the CondaQA driver). Gen 4 instead tests a different question. That is legitimate (Gen 3
  (d) only forbids re-running a kept block without naming it, and Gen 4 re-runs none), but the divergence should be on
  record, like Gen 3's `fable_gen2_audit.adopted`. Fix: add `fable_gen3_audit` with the verdict, what is adopted (G3-5
  argmax report kept, G3-8 timing) and "recommendation deferred: musique32 ablation not run; condaqa attribution remains
  open".

### P4-7 (medium, predictions): three are not scoreable, and one band straddles a floor

- Not falsifiable as written: `gate1_error.condaqa` "about the baseline", `paws` "about the baseline", `wide_k` "small
  gain at most". Suggested numbers (none of Gen 3's long-state blocks; r9 + intent):
  - condaqa .50-.58 (baseline .5313, floor edge .579)
  - paws .12-.14 (baseline .131; paws32 absent)
  - wide_k .09-.11 (baseline .1009)
  - needle and noise inside their floors
- Fable G3-1 showed CondaQA can fail on one seed's abstain collapse. Pre-register the per-seed `dont_know` pick share as a
  report-only reading next to the slice (Gen 3 s2 was .645; baseline seeds .02-.17).
- `ood` .10-.125 against the Gate 1 ood floor of .1156 (with CI > 0) and the refuting pattern at > .13. The first-match
  order is consistent: an ood floor failure at .116-.13 matches neither (c) (<= .13), (d) (excludes ood) nor (b) (needs
  every floor), so it falls to (e). State that explicitly ("(e) includes an ood floor failure below .13: dose-limited
  intent junk confidence"), so the reading of a likely outcome is fixed in advance.
- Checked and fine: the baseline block is identical to Gen 3's and to best.json. The first-match order (a)(c)(d)(b)(e)
  is complete. Every other band has a number. `ood_error_definition`, the argmax-injection clause and the SNIPS split
  are carried over.

### P4-8 (low, code): the ensemble flip check is never applied

`teacher32_gate.py:115` gives each ensemble row a single `shift_argmax`, so `gate_v2` computes flip = 0. At `:126` the
members' worst flip is written into `ge["flip"]`, but `ge["fails"]` is not recomputed for it (position_gap is,
`:121-123`). No effect here, because the members passed flip (max .075 <= .10). Fix: append `"flip"` to `ge["fails"]`
when `ge["flip"] > flip_max`, and recompute `usable`.

### P4-9 (low, notes)

- 2 of the 4,000 block groups (one banking77, one massive row) also appear in r9, as `ood` views (`#21+/none`,
  `#21+/unrelated`) with junk states. No shared text and no protected-set impact. Record it in the report.
- The `build_intent_soft_mix.py` docstring still says the block readings "are calibrated" with "content-free prior from
  the block session". The code follows the gate's `calibrate` flag (`:72`, false for v2). That is correct; the docstring
  is stale.
- The protected-set scan of r10 (`doc/runs/scan_train_r10_mix100k.json`) covers 11 sets. The gazelle93 pressure set and
  the sealed / diagnose halves are not named in it, as in Gen 2 and Gen 3. The block is the banking77 / clinc150 /
  massive train split, so the risk is negligible, but the scan's coverage statement should say so.

### P4-10 (verified): data

- `train_r12_intentB.jsonl`: 61,388 lines, sha256 `b5c86c88…41db` (equal to the report and the amendment; the Kaggle copy
  is identical). Lines 1-57,388 are byte-identical to `data/mayaz_v2_17m/train_r9_nodrop.jsonl` (sha `4c34387c…`), and
  the last line ends in a newline.
- Block ids equal `intent_soft/block.jsonl` ids **in order**. 4,000 unique ids and groups. 0 id, group or row_id overlap
  with fold or fold2, and 0 group overlap between fold and fold2.
- Every block target sums to 1 and has no negatives. Keys equal the option keys. Gold is the argmax with a margin >= .15
  on every item. `n_options` matches. `how`: legacy 3,940 and gold 60 (the 60 targets equal the originals).
- Schema: the top-level key tuple is identical to r9's. The meta keys are r9's minus `kd`, plus `teacher32`
  (`label_source` teacher32 / gold_v2). The trainer does not read `label_source` or `kd`.
- Every block line is the r10 intent32 line with the same id, **verbatim on every field except `target`**, with meta equal
  except `block` (intent32 to intent_soft), `label_source` and `teacher32`.
- `check_trainable(allow=empty)` passes on the block (P3-10 analogue; releasable: false as stated).
- Reproduction: re-running `teacher32_gate.rows_for(calibrate=False)` on `runs/teacher32/{qwen,mistral}_block`, then the
  log-space mean and `letters.target(..., tau=1.3197, "B")`, reproduces every block target with max |diff| = 0 and the
  same `how` on all 4,000. Block ensemble accuracy is .9545 and member disagreement .049.

### P4-11 (verified): contamination

The r10 scan records 0 hits (exact / segment / near) for intent32 against all 11 sets (gate1, proxy_dev, v1/v2
calib_dev, v1 test / eval / calib_holdout / calib, jevbench_public, proxy_dev_32, yesno_dev). Independent spot check
(normalised exact `state` match, and for JevBench any string of 15+ characters): **0 hits** in proxy_dev_32 A/B,
holdout_32, v1 calib_dev / calib_holdout / calib / test, v2 calib_dev / calib_holdout / test, the 17M calib_dev, yes/no
dev A/B, all 9 Gate 1 suites, the 17M proxy_dev A/B, and JevBench public easy / original / hard. Group / row_id
overlap with Gate 1, proxy-dev-32, holdout_32, calib_dev, calib_holdout, v1 test and yes/no dev is 0. The teachers saw
only block / fold / fold2 lines (the `teacher32_input` dataset holds only those three files and the code). Half-B
contents were only hashed and never displayed.

### P4-12 (verified): training config and ratchet baseline

`g32-4a.json` / `g32-4b.json` differ from `g32-3a.json` / `g32-3b.json` only in `train_file`, `cid`, `recipe`,
`arm.recipe` and `note`, per candidate (the full flattened diff). `research/v2-32m/best.json` is still `g32-1-lr12e5`
with seeds s0-s3 (gate1 / jev / proxy / yesno paths present). Steps scale to .872x Gen 3's (61,388 / 70,388), as
estimated. The v2gen kernels are not staged yet, so the P3-6-style wiring check (marker glob, data version Ready) must
be done at staging.

### P4-13 (verified): readout, back-mapping, averaging

- `order(k, s)[j] = (j + s) mod k` is the option at letter j. `aggregate` writes `z[order] = deb`, which maps letters
  back to options (`letters.py`, `aggregate`). Spot check on raw readings: a K = 5 item's peak letter moves B, A, E, D
  across shifts 0-3, and every one maps to the gold option index 1.
- `shift_gold_hit` uses `order(k, s).index(gold)`, which is correct. The K <= 4 shifts are all cyclic and the K >= 5
  offsets are {0, K//4, K//2, 3K//4}.
- The scorer restricts generation to the K letter token ids (asserted single tokens after "Answer: ("), and every
  letter's log-prob is asserted present.
- The v2 prior is zeros, so `deb` is the renormalised raw reading. The shift average is a log-space mean that is then
  renormalised. The ensemble is the mean of the members' log-softmaxed z, identical in the gate (`teacher32_gate.py:113`)
  and the builder (`build_intent_soft_mix.py:76`), and the item order is aligned (same `items` dict).
- tau: the blend uses 2.0 and the rule uses the fold2-fitted 1.32 (P4-4). The tau was fitted on fold2, never on the
  block. The calibrate flag flows from gate to builder (`gate["calibrate"] = false` read at `:72`; the report records
  `calibrate: false`).

## Checklist

| # | item | result |
|---|---|---|
| 1 | gate v1 / v2 pre-registration and timing | v2 committed before fold2 (3.6 min); content partly post-hoc (P4-3) |
| 2 | code: shifts, back-mapping, ensemble, tau, calibrate flag | correct; tau of the .8 rule unspecified (P4-4); ensemble flip not enforced (P4-8) |
| 3 | data: prefix, counts, sha, ids, targets, schema, contamination | PASS (P4-10, P4-11) |
| 4 | training config, best.json | PASS (P4-12) |
| 5 | predictions and partition | 3-family vs 4-family mismatch (P4-1); unscoreable bands, ood floor zone (P4-7); Fable Gen 3 not cited (P4-6) |
| 6 | target sharpness | stated honestly, but the partition over-reads it (P4-2) |
