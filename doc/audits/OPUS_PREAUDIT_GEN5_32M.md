# Opus pre-audit: 32M Generation 5 (g32-5, intentC) before any training GPU

Independent, read-only pre-audit, 2026-11-04 (08:30 IST), of the Gen 5 pre-registration draft
(`research/v2-32m/generations/g32-5.amend.json`, `g32-5a.json`, `g32-5b.json`, `g32-5.json`, all **untracked**) against
its spec, the Fable Gen 4 post-audit §6 (`doc/audits/FABLE_AUDIT_GEN4_32M.md`), and against `g32-4.amend.json`. Also
audited: the code commits `140dd61` (`letters.py` arm C, `fit_tau_soft`, tests), `8f78178`
(`build_intent_soft_mix.py --arms C`), `8d53dc3` (judge yes/no record), `df07282` (`g32_ood_reading.py`), and the data
(`data/mayaz_v2_32m/train_r12_intentC.jsonl` + report, its Kaggle and `doc/runs` copies). "Verified" means recomputed
here (`nice -n 15`, JSON / numpy only, no GPU, no Kaggle). The raw teacher readings
`runs/teacher32/{qwen,mistral}_block` were re-aggregated with the builder's own path. `tests/teachers/test_letters.py`
was run: 9 pass. `g32_ood_reading.py` was run on the Gen 4 outputs. No item text is quoted. Half B, holdout_32,
calib-holdout and the JevBench sealed items were not opened. The scratch script `chk5.py` and `ood4.json` are in the
session scratchpad.

Engineer decisions taken as given: the 32M mandate, the Gen 5 = intentC approval (Fable §6), the one-change scope
(training file only), the 4-family half-A selection score and its threshold (P4-1), the first-match partition
(a)(c)(d)(b)(e), and the local 35 s rebuild (recorded in `environment_note`; see P5-10).

## Verdict: CLEAR WITH FIXES

The training file is what the amendment says, and the target rule is what Fable specified. The details:
- r9 is a byte-identical prefix.
- The block's ids, order and every field except `target` / `meta.teacher32` are identical to Gen 4's.
- `tau_soft` refits to 3.84519 and the mean p(gold) to .72026.
- Every block target is reproduced from the raw readings (max |diff| 2e-6 at the rounded tau).
- Nothing new enters the scan boundary.
- The configs differ from Gen 4's only in `train_file` / `recipe` / `arm.recipe` / `cid` / `note`.
- The judge change is record-only and cannot alter a verdict.
- `g32_ood_reading.py` reproduces Fable G4-1 exactly.

Nothing in the artefacts would corrupt a training run.

Four things must change before dispatch:
- **P5-1 (procedural).** Commit the pre-registration and the merged config at least 10 min before the push, with the
  audit records.
- **P5-2 (pre-registration integrity).** Arm C is a teacher-only target rule that the gate v2 decision table did not
  permit ("arm B only"). Run under gate v2, it is exactly the "run where teacher mass matters" that P4-3 and Fable G4-10
  said needs gate v3. The waiver is defensible, but the amendment has to state it.
- **P5-3 (decisive reading).** Branch (i)'s block-source condition is "<= the baseline's .2063". That is a coin flip
  under a complete removal of the cost. The (ii) pattern is ambiguous (AND / OR) and rests partly on a 55-item reading
  with a baseline seed SD of .09. The unnamed outcome region has no pre-named next step.
- **P5-4 (dispatch).** The stager needs the 32M data arguments and a Ready data version 5. None of that is in the
  record.

Recommended: P5-5 (report-only confound readings), P5-6 (scorability), P5-11 (budget wording).

## Findings

### P5-1 (medium, procedural; required): the pre-registration is not committed and carries no audit records

- `git status`: `g32-5.amend.json`, `g32-5a.json`, `g32-5b.json`, `g32-5.json` and `doc/runs/report_train_r12_intentC.json`
  are untracked. The judge's `record_times` reads the amendment's add-commit time. The four code commits (08:24:26 IST)
  are local only; `origin/v2-research` is at `624c8fd`.
- Compared with `g32-4.amend.json`, three keys were dropped: `opus_preaudit`, `teacher_gate` and the Fable-audit
  citation (`fable_gen3_audit` in Gen 4). Nothing replaces them. The amendment cites "the Fable Gen 4 audit §6" only in
  free text.
- Fix:
  - Add `fable_gen4_audit`: the report path, its verdict ("procedure PASS, partition (d)"), what is adopted (§6 spec,
    G4-3 stability clause, G4-6 dont_know / length prior, G4-8 judge yes/no, G4-9 dispatch file), and the
    conditional follow-on ("r9 + musique32 as in the Gen 3 audit §6 if about 7 h of the week remain; its own
    pre-registration").
  - Add `opus_preaudit` with this report and the adopted fixes.
  - Commit the amendment, the configs, `g32-5.json` and the `doc/runs` report together, at least 10 min before the
    first push.
  - Push the code commits so that the record's commits exist on the remote.
  - Write the push time to `g32-5.dispatch.json`.

### P5-2 (high, pre-registration integrity; required, record only): arm C runs teacher-only targets that the gate v2 decision table did not allow, under a gate the audits said must not carry teacher mass

- Gate v2's decision table (`research/v2-32m/teachers/intent_gate_v2.json` `decision`) reads: "usable not
  pure-eligible: full block labelling, **arm B only**". The ensemble is usable and not pure-eligible: sharp share
  .71 / .68 > .60, plus raw_tv. Arm C is a third rule written after the gate result. The builder says so itself:
  "arm C needs only a usable ensemble (no pure claim)", in `build_intent_soft_mix.py` around line 105.
- P4-3 and Fable G4-10 both state that gate v2 was acceptable "only because arm B barely depends on the teacher" and
  that "a pre-registered gate v3 is still required before any run where teacher mass matters". In arm C the teacher's
  distribution *is* the target on 3,940 items: TV to the item targets is .27 overall, and .41 / .50 at 6-20 / 21+.
  21+ is the bucket gate v2 leaves unchecked (P4-3). Fable §6 recommends arm C without addressing this.
- Why the waiver is still defensible:
  1. The pure-eligibility failure was sharp share, meaning pure targets would be near one-hot. `tau_soft` removes that
     by construction: block max p(gold) at the 95th percentile is .937, so no item is above the .99 sharp threshold.
  2. raw_tv is the content-free statistic P4-3 called degenerate.
  3. Gold stays on top by .15 on every item (verified), so the teacher shapes the softness and the non-gold mass, not
     the label.
  4. Gen 5 is a probe of label type at fixed dose, not the r9 relabel that gate v3 is meant to guard.
- Fix: add a `teacher_gate` key that says, in substance: "Gate v2 (`teachers_32m_intent_pilot_v2.json`) decided arm B
  only. Arm C is a post-gate rule (Fable Gen 4 §6), adopted because the pure-eligibility failure (sharp share) is
  removed by `tau_soft` (no block target above .99) and raw_tv is degenerate (Opus P4-3). Gate v3 is waived for this
  probe only, because gold is kept on top and no r9 item is relabelled. It remains required before any r9 relabel. A
  branch (i) result is a finding about *these two teachers' softened distributions*, including the 21+ bucket that
  gate v2 does not check, and not about soft labels in general." Carry `ensemble_fold2` (acc .967, tau 1.32) over from
  Gen 4.

### P5-3 (high, decisive reading; required): branch (i) is a coin flip under full success; (ii) is ambiguous; the unnamed region has no next step

Verified with `g32_ood_reading.py` on Gen 4. It reproduces Fable G4-1 to four decimals:

| reading | baseline mean (seeds) | seed SD | Gen 4 mean (seeds) |
|---|---|---|---|
| block-source off-topic confident (n 332) | .2063 (.199 / .196 / .220 / .211) | .011 | .2236 (.232 / .226 / .202 / .235) |
| clinc150 junk confident (n 55) | .6864 (.709 / .655 / .800 / .582) | **.092** | .7727 |
| off-topic mean max-prob (n 400) | .3076 | .006 | .3261 |
| typed_decisions junk confident (n 34) | .4632 | .22 | .6471 |

- **Branch (i)**, "block-source <= the baseline's .2063": if the soft recipe removed the cost entirely, Gen 5's 4-seed
  mean would sit at the baseline's .2063 with SE about .0055. It would land at or below .2063 about half the time. The
  most informative outcome would then fall to "unnamed" with probability around .5. A threshold at the midpoint between
  the two recipes, .2150, gives about .94 under full removal. Under "label type irrelevant" (Gen 5 = Gen 4, SE about
  .0076) it gives about .13, and less jointly with the mean <= .1156 condition. For the mean condition alone, Gen 4's
  .1206 at seed SD .0088 gives about .13.
- **Branch (ii)**, "with Gen 4's pattern (clinc150 junk confident >= .75, off-topic mean max-prob >= .32)": the clause
  does not say whether both are needed. The clinc150 condition sits inside the baseline's own seed range: baseline s2
  reads .800. Off-topic mean max-prob is the sensitive reading (Fable G4-1: t +4.1, no overlap).
- **Floor vs branch.** The Gate 1 ood verdict uses the pooled seed floor (Gen 4: .0103, minimum .01) **and** CI lower
  > 0. The branches use the fixed cutoffs .1156 / .13. A mean in (.1156, .13] can therefore pass the ood floor (wider
  pooled floor, or a CI that includes 0), landing in partition (b) with branch (ii). Partition (d) can also hold with
  branch (i) when another floor (e.g. condaqa) fails. The amendment does not say whether (d) + (i) is a label-type
  finding.
- **Unnamed region.** For example, a partial removal (mean about .113, block-source about .215) is "reported as not
  matching a branch; no label-type claim". Fable's premise was "either outcome ends a line". The record should say what
  happens next when neither line ends.
- Fix (wording in `predictions.gate1_error.ood.branches`, before the commit):
  1. (i): recipe mean <= .1156 AND block-source confident <= **.2150** (the midpoint of baseline .2063 and Gen 4 .2236).
  2. (ii): recipe mean in (.1156, .13] AND off-topic mean max-prob >= **.317** (the midpoint of .3076 and .3261; or keep
     .32, but state AND). clinc150 junk and typed_decisions are report-only.
  3. State that the branches are keyed on these fixed cutoffs whatever the floor verdict, and that the branch reading
     applies under (b) and (d) alike. A failing non-ood floor is named separately.
  4. Unnamed: "inconclusive at 4 seeds: neither the r9 relabel nor the closure of the intent line; report Gen 5 - Gen 4
     on ood error, block-source share and max-prob with seed t; the next generation is r9 + musique32".
  5. Add an `expected_branch`, so the prediction scorecard has an ood entry: Gen 4's amendment had a band, Gen 5's has
     none.

### P5-4 (medium, dispatch; required): the stager arguments and the data version are not recorded

- `scripts/kaggle_stage_v2gen.py` defaults to the 17M layout: `--data-dir data/mayaz_v2_17m`, `--data-ds
  mayaz-v2-17m-data` and `--data-marker v2_17m_report.json`. The kernel locates the data with
  `one(f"{INPUT}/**/{marker}")` (`kaggle/v2gen/run_v2gen.py:70`). On a 32M generation, a default marker fails at kernel
  start-up, and a wrong data dataset fails at training-file open. Both are cheap failures, but both cost a push cycle.
- `data/kaggle/v2_32m_data/` holds `calib_dev.jsonl`, `train_r12_intentC.jsonl` (sha `1688701e…`, verified identical),
  `report_train_r12_intentC.json` (identical in all three copies, sha `ac1300ab…`, with `by_block` including
  `intent_soft: 4000`) and `dataset-metadata.json` (`oceanhave/mayaz-v2-32m-data`). The judge finds the report through
  `train_report` (`DATA_DIR` 17M first, then `data/mayaz_v2_32m`). It is not in the 17M dir, so the 32M copy is read,
  `blocks` = r9's nine + `intent_soft`, and no family is excluded (no musique32). That is correct.
- The data dataset version must contain the intentC files. Gen 4 used v4, which holds intentB. Under the stale-mount
  rule, v5 must read Ready before the push. Fable §6 asked for this explicitly; the amendment omits it.
- Fix: in `g32-5.dispatch.json`, record the stager command (`--tier mayaz-32m --data-dir data/mayaz_v2_32m --data-ds
  mayaz-v2-32m-data --data-marker report_train_r12_intentC.json`, plus the backbone revision and export chunk as in
  Gen 4), the data version number (expected 5) with its Ready time, and the code version. Before the push, check that
  the staged `JOB` carries `train_sha256 = 1688701e…` for all four cids. The stager writes it from the report.

### P5-5 (medium, interpretation; recommended, report-only): what "label type" bundles, and the better softness reference

Verified on the data:
- **Overall-mean fit vs per bucket.** `tau_soft` is fitted to r9's teacher-choice mean over **all** choice types (.7203,
  22,876 items). Per bucket the block tracks that reference within .04, except 6-20 (.576 vs .641). The relevant
  reference, though, is r9's **same-source** intent items, the same three templates (P4-2). Bucket by bucket, r9's
  teacher-labelled banking77 / clinc150 / massive items read: 2 .861, 3-5 .725, 6-20 .561, 21+ .445. The block reads
  .873 / .760 / .576 / .469, which is **matched or slightly sharper** (+.01 to +.035) in every bucket. The pooled
  same-source mean (about .60-.62) is lower than .72 only because r9's intent items are 21+-heavy. So fitting to the
  overall mean does not create a softness confound against the same-template items; matching per bucket would have
  changed little. Bucket mix is a confound for the *amendment's stated reference*, not for the design. State this; it
  strengthens the "at r9's softness" claim.
- **By source:** block p(gold) is banking77 .692, **clinc150 .774**, massive .695. clinc150 stays the sharpest source,
  and clinc150 junk is the source that carried Gen 4's effect. Report per source next to the ood readings.
- **Margin and disagreement:** 259 of the 3,940 soft targets are margin-bound (teacher margin < .15 at `tau_soft`, so
  gold is lifted by `enforce_margin`, a small mix toward one-hot gold). On 122 of them the teacher's argmax at
  `tau_soft` is not gold, and the target is a near-tie with gold .15 above the teacher's pick (in Gen 4 these were
  near-hard gold). The block mean p(gold) .7203 includes the 60 gold-kept items at .99; the 3,940 soft items alone read
  .7163.
- **What Gen 5 - Gen 4 identifies:** softness (p(gold) .949 -> .72), the shape of the non-gold mass (gold-smoothed
  anchor -> teacher), and the 122 near-tie targets all move together. That is "label type" as a bundle, which is fine
  for the question Fable posed. A branch (i) result cannot say which component did it.
- TV to the item targets is .271 overall (inside Fable's expected .25-.35; the amendment gives only the bucket values);
  TV to Gen 4's targets is .230 overall.
- Fix: add to `target_softness_report_only` the same-source per-bucket comparison, per-source p(gold), the margin-bound
  count (259), the teacher-argmax-not-gold count (122), the soft-only mean (.7163) and the overall TVs (.271 / .230). No
  rebuild is needed; the train sha is unchanged.

### P5-6 (low-medium, predictions; recommended): three readings are pre-registered without the numbers that make them scorable

- wide_k: "near64 / random64 accuracy >= baseline + .03" names no baseline. Fable G4-4 gives .850 / .865, so the
  thresholds are .880 / .895. Name the tool: the judge does not emit per-cell accuracy, and Fable computed it by hand.
- condaqa: "length-prior correlation reported" has no reference. Give the baseline seeds' corr(passage length,
  p(dont_know)) of -.25 to -.34 and Gen 4's -.16 to -.29 (G4-6), and the pick-share-by-quintile reading. The
  computation lives in no committed script; say "computed by the post-audit".
- injection: the key is named `criterion_report`, but it is a prediction and report-only. Say "prediction (report
  only); the Gate 1 criterion stays seed_max_error .40 / mean_max_delta .02" so nobody reads it as a gate.
- Checked and fine:
  - The baseline block is identical to Gen 4's.
  - The threshold .5956 + 2 x SE comes to about .6075 at the baseline SD; the judge pools SD.
  - The proxy A band .585-.61 (exp .600) brackets Gen 4's .6025.
  - calib-dev .79-.81, yes/no .63-.67, paws .11-.14, JevBench .44-.49 and RSS <= 360 MB are as Fable specified.
  - The partition order (a)(c)(d)(b)(e) is complete.
  - (b)'s "label-type finding only with (i)" matches §6.

### P5-7 (verified): the judge change cannot alter a verdict

`8d53dc3` adds `yesno_bal_acc_seeds` / `yesno_bal_acc` to the per-recipe record `rec`, which is built after
`effective(res)` has set `res["verdict"]`. Nothing downstream reads these keys for a decision. The only other
`yesno_bal_acc` use (`:837`) is the baseline aggregation and is unchanged. `score_all` is the same field `baseline_run`
reads (`:870`). Recomputed for Gen 4: .6307 / .6560 / .6461 / .6516, mean **.6461**, equal to Fable's hand reading
(G4-8). One residual: a present but malformed yes/no JSON would raise after the verdict and before the record is
written. That is cosmetic: re-run the judge.

### P5-8 (verified): data

- `train_r12_intentC.jsonl`: 61,388 lines, sha256 `1688701e…bfc9` (equal to the amendment, the report and the Kaggle
  copy). The first 57,388 lines are byte-identical to `train_r9_nodrop.jsonl` (`4c34387c…`), and the file ends in a
  newline. Gen 4's file still hashes `b5c86c88…`.
- The block's ids equal `intent_soft/block.jsonl` and Gen 4's block, **in order**. Against Gen 4, every field is
  identical except `target` (3,940 lines) and `meta.teacher32` (4,000 lines, which gains `arm C`, `how soft`,
  `tau_soft`). `label_source` is unchanged (teacher32 / gold_v2) and the top-level key tuple is identical. No new item,
  group, row id or text, so P4-11's contamination result (0 hits, 11 sets plus the spot check) carries over.
- Targets: every one sums to 1 with no negatives, and gold leads by >= .15 on all 4,000. `how` is soft 3,940 / gold 60.
  The 60 gold-kept targets equal the item targets, and the against-gold rule still reads tau 1.3197 (the same 60 as
  Gen 4).
- Reproduction: aggregating the raw readings with `TG.rows_for(calibrate=False)`, taking the log-space member mean and
  calling `letters.target(..., "C", tau_soft=3.8452)` reproduces every target (max |diff| 2.1e-6, from rounding tau).
  `fit_tau_soft` refits **3.84519** and the block mean p(gold) **.72026** (target .72026, r9's 22,876 teacher-choice
  items). Quantiles, by-bucket p(gold), entropy and TV in the amendment equal the report. The bisection is monotone on
  this block: 60 halvings in log tau between .5 and 50, unique root.
- Rule vs spec: teacher-only `softmax(z_ens / tau_soft)`, `enforce_margin(.15)`, no alpha blend, against-gold items
  keep the item target. This is what §6 specified. The new test covers agree, disagree and against-gold cases plus the
  fit.

### P5-9 (verified): configs and baseline

`g32-5a.json` / `g32-5b.json` / `g32-5.json` differ from `g32-4a` / `g32-4b` / `g32-4.json` only in `train_file`,
`recipe`, `arm.recipe`, `cid` and `note`, per candidate (full flattened diff). The seeds, schedule, backbone revision
and export chunk are unchanged. The amendment's `baseline`, `seed_max_error`, `mean_max_delta`, `selection_rule`
(recipe name aside) and `ood_error_definition` equal Gen 4's.

### P5-10 (low, environment): the rebuild ran locally

Fable §6 and the environment rule put dataset builds on a Kaggle CPU notebook. The arm C rebuild ran locally (35 s,
recorded honestly in `environment_note`) and is reproduced here. No fix is needed for Gen 5. Keep larger rebuilds on
Kaggle.

### P5-11 (low, budget): fits; make the cap wording unambiguous

15.87 h used + about 2.2 h = about 18.1 h. The MayaZ cap is 25 h (Kaggle's weekly quota less the engineer's 5 h
reserve), which leaves about 6.9 h, enough for the conditional r9 + musique32 (2.2 h). The amendment's "cap 25 h
(engineer: 5 h reserved)" reads as if the reserve were inside the 25 h. If it were, the follow-on would land at about
20.3 h against a 20 h ceiling. Fix: write "MayaZ cap 25 h (the 5 h reserve is outside it)". Re-read the quota before
the follow-on.

## Checklist

| # | item | result |
|---|---|---|
| 1 | target rule = Fable §6; tau_soft fit reproducible and reported | PASS (P5-8); overall-mean fit is not a confound against same-template items, label type is a bundle (P5-5) |
| 2 | r9 prefix, block ids / order / text, contamination | PASS (P5-8) |
| 3 | judge change cannot alter a verdict | PASS (P5-7) |
| 4 | ood reading definitions vs branches; un-named regions | the script is correct and reproduces G4-1; branch (i) threshold, (ii) AND/OR, floor-vs-branch and the unnamed next step need fixing (P5-3) |
| 5 | threshold / baseline, partition order, bands | PASS; scorability gaps (P5-6); no ood expected branch (P5-3) |
| 6 | Kaggle data dataset and the report locator | contents and `by_block` correct; stager args and v5 Ready not recorded (P5-4) |
| 7 | budget | fits (P5-11) |
| — | gate integrity for teacher-mass targets | record the arm C deviation and the gate v3 waiver (P5-2) |
| — | commit timing / audit records | not committed; `fable_gen4_audit` / `opus_preaudit` missing (P5-1) |

Required before push: P5-1, P5-2, P5-3, P5-4. Recommended: P5-5, P5-6, P5-11. None of them needs a rebuild; the train
sha `1688701e…` stands.
