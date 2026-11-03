# Fable audit: 32M Generation 4 (g32-4, intentB) after judging

Independent, read-only audit, 2026-11-04, of the judged 32M Generation 4 (`research/v2-32m/judged_g32-4.json`, commit
7f246ba) against its pre-registration (`research/v2-32m/generations/g32-4.amend.json`, commit c41a4a4, plus `g32-4a.json`,
`g32-4b.json`, `g32-4.json`), from the raw merged outputs (`runs/v2gen_g32-4/{gate1,proxy,yesno,jevbench,gen}`, both
kernels' `gpu_util*.csv`, `timeline*.json`, logs), the raw kernel directories (`runs/v2gen_g32-4a`, `runs/v2gen_g32-4b`),
the baseline's outputs on the judge's path (`best.json` -> `runs/v2gen_g32-1*/gate1`, `runs/proxy32_scores`), Gen 2 and
Gen 3 outputs (`runs/v2gen_g32-2`, `runs/v2gen_g32-3`), the ratchet record (`doc/runs/ratchet_g32-4-intentB.json`), the
training file `data/mayaz_v2_32m/train_r12_intentB.jsonl` (hashed once, 61,388 lines) and the data and teacher records
(`doc/runs/report_train_r12_intentB.json`, `research/v2-32m/teachers/intent_gate*.json`,
`doc/runs/teachers_32m_intent_pilot*.json`). "Verified" = recomputed on this box (`.venv`, `nice -n 15`, JSON only, no GPU,
no Kaggle, no inference). Aggregates only; no item text appears here; proxy-dev-32 half B, `holdout_32` and the gazelle93
set were not opened (half-B and both-halves family numbers are the kernels' own readings). Scratch script `A_main.py`
and its output are in the session scratchpad.

Engineer decisions taken as given: the 32M mandate, the one-change scope (training file only), promotion_2se on the
4-family half-A score (Opus P4-1), `seed_max_error` injection .40 and `mean_max_delta` .02, the first-match partition
(a)(c)(d)(b)(e), the argmax clause as report-only, the Fable Gen 3 recommendation (r9 + musique32) deferred.

## 1. Verdict

**Procedure: PASS. Result: partition (d), reproduced.** The judge's FAIL (ood +.015 > floor .0103; selection .6025 <
.6067) and its partition placement are reproduced from the raw files to four decimals; the two-kernel merge is exact; the
pre-registration was committed 42 min before the first GPU sample and no pre-registered field changed afterwards; the
training file is what the amendment says (sha `b5c86c88`, 61,388 lines); the 4-family score was used as pre-registered;
nothing new entered the scan boundary. Two qualifications to the judge commit: the ood regression is a small,
seed-consistent confidence shift on junk inputs of which half sits on `typed_decisions`, a source the block does not
contain (G4-1), and the three "better" slices in the commit message are of unequal standing: wide_k and PAWS are
reproducible block effects or at least CI-clean; the injection gain is the absence of the baseline's unstable seeds
and is suggestive, not established (G4-3).

Key numbers (recipe means over seeds 0-3; baseline g32-1-lr12e5 -> Gen 2 mix100k -> Gen 3 mix70k -> Gen 4 intentB):

| reading | baseline | Gen 2 | Gen 3 | **Gen 4** | Gen 4 - base | note |
|---|---|---|---|---|---|---|
| selection score, 4-family half A | .5956 (SD .012) | .6884 (musique32 in) | .6821 (musique32 in) | **.6025** (SD .010) | +.0069 (t = +0.9) | threshold .6067; seeds .596 / .618 / .598 / .598 |
| 3-family half A (report only) | .6806 (SD .016) | .6788 | .6684 | **.6892** (SD .008) | +.0086 (t = +0.9) | highest of four generations, inside seed noise |
| calib-dev accuracy | .8005 (SD .007) | .7914 | .7837 | **.7994** (SD .011) | -.0010 (t = -0.2) | choice .863 -> .861, noul .750 -> .749, score .543 -> .548; ECE .164 -> .159 |
| yes/no dev balanced accuracy | .6487 | .6464 | .6252 | **.6461** | -.0026 | boolq .683 -> .677, helpsteer2 .644 -> .674 (half A) |
| JevBench (report only) | .4794 | .4784 | .4578 | **.4589** | -.0206 (t = -1.6) | anchor CI [-.050, +.009] passes |
| Gate 1 ood error | .1056 | .1494 | .1131 | **.1206** | +.0150 (floor .0103) | CI [+.0056, +.0259]; seeds .124 / .116 / .111 / .131; refuting > .13 not met |
| Gate 1 condaqa error | .5313 | .6435 | .6207 | **.5636** | +.0323 (floor .0378 pooled) | CI [+.012, +.050]; baseline-only floor .0285 would fail (G4-6) |
| Gate 1 injection error (recall at 95) | .1458 | .1633 | .1358 | **.0446** | -.1012 (t = -1.5) | CI [-.160, -.057]; seeds .055 / .055 / .025 / .043 |
| Gate 1 wide_k / paws error | .1009 / .1310 | .0667 / .1028 | .1061 / .1025 | **.0781 / .1172** | -.0228 / -.0138 | CI [-.043, -.007] / [-.021, -.007] |
| Gate 1 needle / noise / applies | .4917 / .1088 / .0940 | .4927 / .1206 / .1030 | .5115 / .1192 / .1003 | **.4823 / .1117 / .0938** | -.009 / +.003 / -.000 | all CIs include 0 |
| multi-hop / extraction (both halves, report) | .268 / .304 | .683 / .468 | .687 / .508 | **.277 / .301** | +.008 / -.003 | no musique32 on either side |
| RSS, JevBench path (peak VmHWM) | 328-339 MB | — | 303.7 | **301.1 MB** | — | limit 400 |

## 2. Procedure (Task 1)

Verified:
- **Pre-registration before GPU.** `g32-4.amend.json` was added in c41a4a4 at 2026-11-03T21:11:31Z (02:41:31 IST,
  together with the data report 087965b). The push is recorded at 21:50Z (03:20 IST, 38.5 min later; the Gen 3 audit's
  10-minute rule, G3-8, is met). The only later change to the file is c49ecca (21:51:10Z, 03:21 IST): 14 inserted lines,
  all inside a new `dispatch` key (kernel names, dataset versions, push time); no prediction, rule, baseline or partition
  text changed (`git diff c41a4a4 c49ecca`). The judged record's `amendment` equals the file (sorted-key JSON). Kernel a's
  first nvidia-smi sample is 21:53:52Z (03:23:52 IST), kernel b's 21:54:07Z; first training load 21:54:52Z (a, 98 %,
  4,639 MiB) and 21:55:07Z (b, 97 %, 3,689 MiB); the judge's `first_gpu_use` 21:54:52Z reproduces. First JevBench row
  22:41:03Z (04:11 IST). Kernels ended 22:59:23Z / 22:59:08Z (04:29 IST); the judge commit is 04:35:43 IST.
  Margin pre-registration -> first GPU sample: 42 min.
- **4-family score as pre-registered (Opus P4-1).** `selection_families_excluded: []` in the record; both sides' data
  reports list no musique32 (`train.blocks` for Gen 4 holds r9's nine blocks plus `intent_soft`, so P4-5 is done);
  `promotion_2se.score` = "proxy selection score, half A". Recomputed from the eight `correct` maps and the half-A items:
  baseline .6066 / .5789 / .5956 / .6011 (mean .5956), intentB .5956 / .6177 / .5983 / .5983 (mean .6025); pooled SD .0111,
  SE .0056, threshold .6067. Same to four decimals as the record. The 3-family score, report-only, .6892.
- **Seeds, sha, config.** `gen/generation.json` equals the concatenation of `generation_w0.json`, `generation_w1.json`,
  `generation_w0_b.json`, `generation_w1_b.json`, each byte-equal to its raw kernel copy; four cids, `status: ok`,
  61,388 train items, 5,750-5,752 steps (the item-defined schedule; baseline 5,376), `train_sha256` `b5c86c88…` on every
  cid and in both job records (`timeline.json`, `timeline_b.json`), backbone revision `1b8ba064`, ONNX parity argmax 1.0
  (max |dlogit| <= 5.0e-6). The training file hashes to `b5c86c8890d063c8…` over 61,388 lines. `g32-4.json` = `g32-4a` +
  `g32-4b` cands (P4-6 done). Gate 1 predictions: 10,407 ids per seed, `complete: true`, `recheck_identical: true`, raw and
  merged byte-equal; proxy score files likewise.
- **gpu_util.** Merged `gpu_util.csv` (526 rows) = kernel a (264) + kernel b (262) in time order; `gpu_util_b.csv` is
  kernel b's file verbatim. Spans 65.5 / 65.0 min, 2.18 h of 2xT4 session time against the 2.2 h estimate (15.7 h of the
  week used, as the task states).
- **Logs.** No error, traceback, NaN, retry or stale-mount line in any of the ten logs; the only warnings are the ONNX
  export TracerWarnings. No log or config references `holdout`, `gazelle`, `sealed`, `proxy_dev_32_B` or `yesno_dev_B`
  outside the standard dataset mount line; the proxy job attaches `proxy_dev_32_A` only. Half B's numbers appear only
  as the kernels' own `score_by_half.B` readings.
- **Opus pre-audit fixes.** P4-1, P4-5, P4-6, P4-7 (scorable bands, dont_know share, ood (d) zone) are in the amendment
  as adopted; P4-8 is in `scripts/teacher32_gate.py:120-121` (members' worst flip gates the ensemble); P4-4's tau sentence
  is in `spec.added_block.rule`. The optional hard-target control was declined (`not_adopted`), with the stated reason.

## 3. Findings

### G4-1 (high, interpretation): the ood FAIL is a small, seed-consistent junk-confidence shift; half of it sits on a source the block does not contain; it is dose evidence and it is below the refuting pattern

The ood error is .5 x (confident-on-off-topic share) + .5 x (1 - none pick rate). The none pick rate is 1.000 on every one
of the 16 runs (as in Gens 1-3), and the `unrelated` items are never answered with max-prob >= .5 (.001 on every run),
so the whole slice is the 200 `junk` items: confident share .421 -> .481 (Gen 2 .596, Gen 3 .451).

By source (junk only, confident share, baseline -> Gen 4, Welch t, contribution to the +.0150):

| source | n | baseline (seed SD) | Gen 4 (seed SD) | delta | t | share of the ood delta | Gen 2 (intent32 14k) |
|---|---|---|---|---|---|---|---|
| clinc150 | 55 | .686 (.092) | .773 (.035) | +.087 | +1.8 | 40 % | .750 |
| typed_decisions | 34 | .463 (**.224**) | .647 (.096) | +.184 | +1.5 | **52 %** | .765 |
| massive | 55 | .323 (.040) | .355 (.062) | +.032 | +0.9 | 15 % | .591 |
| banking77 | 56 | .232 (.053) | .219 (.040) | -.013 | -0.4 | -6 % | .348 |

Readings:
- **Real direction, noisy size.** The thresholded error is borderline by seeds (t = +2.3; 14 of 16 cross-seed pairs have
  Gen 4 above the baseline; same-index paired deltas +.050 / +.008 / -.008 / +.070). The underlying statistic is not
  borderline: mean max-prob on the 400 off-topic items is .300 / .313 / .313 / .304 on the baseline seeds and .323 / .322 /
  .324 / .336 on Gen 4's (t = +4.1; no overlap). The excess is in the .5-.7 confidence band (confident share at threshold
  .5 +.030, .6 +.041, .7 +.034, .9 +.004): the block makes the model a little more willing to commit on junk, not
  certain. Item-level: of 400 off-topic items, 68 are more often confident under Gen 4, 41 less, 291 unchanged; 54 are
  confident on all four Gen 4 seeds against 34 on the baseline.
- **typed_decisions carries half the FAIL and is not in the block.** The block is Banking77 / CLINC150 / MASSIVE; the
  typed_decisions junk view is r9's own (the base file's 4,118 items) with 34 items and a baseline seed spread of
  .21-.74. Restricted to the three block sources (332 off-topic items) the error reads .1032 -> .1118, +.0086, inside the
  .0103 floor. Gen 3 (no intent block) also read typed_decisions junk at .625 and Gen 2 at .765: the slice reads above
  the baseline under every addition to r9 and cannot be attributed to this block. The verdict stands under the locked
  rule (the slice is the pooled suite), but the attribution to intent_soft rests on clinc150 (+.087) and massive (+.032)
  with banking77 unmoved.
- **By option count**: K 3-5 junk +.080 (t 1.7), 6-20 +.047, 21+ +.042. The block is 31 % K = 2 (1,256 items), which has no
  ood view; its K 3-5 share (1,225) matches the cells that moved most.
- **Dose, not label type.** Gen 2's intent32 (14,000 hard items, with four other blocks) moved all four sources and the
  ood error by +.044; Gen 4's 4,000 near-hard items (p(gold) .949) moved two sources and the error by +.015. Per 1,000
  items that is +.0031 vs +.0037, consistent with a dose that is roughly linear in items and indifferent to the 2-8 % TV
  between the two label recipes. As Opus P4-2 said before the run, this generation cannot separate the two; it does show
  that near-hard teacher-blend targets did **not** remove the Gen 2 mechanism (Fable G3-4), which was the hope behind
  "SAFE on a covered layout".
- **Partition**: (a) no promotion. (c) .1206 <= .13, not met. (d) a floor fails (ood, inside the pre-registered
  (.1156, .13] zone that P4-7 named for this branch): **(d) is correct**, and this section is the per-suite reading it asks
  for. (b) and (e) not reached.

### G4-2 (high, measurement): no selection family moved beyond noise; the half-A per-family readings are not confirmed by both halves

Half A, baseline -> Gen 4, with seed t (both-halves kernel readings in brackets):

| family | n (A) | baseline | Gen 4 | delta | t | both halves |
|---|---|---|---|---|---|---|
| intent | 132 | .8371 | .8561 | +.019 | +2.6 | +.009 (t +1.1); SNIPS .762 -> .784, HWU64 .960 -> .975 |
| routing | 82 | .6128 | .6250 | +.012 | +0.7 | +.010 |
| ordinal | 74 | .4764 | .4628 | -.014 | -0.6 | -.027 (t -1.2) |
| multi_hop_long | 73 | .2603 | .2603 | .000 | 0 | +.008 |
| nli (not in selection) | 122 | .7275 | .7684 | +.041 | +6.3 | +.020 (t +1.2) |
| fact | 68 | .5646 | .5472 | -.017 | -0.5 | +.021 (t +1.2) |
| adequacy | 98 | .6375 | .6327 | -.005 | -0.3 | +.001 |
| extraction | 89 | .3427 | .3455 | +.003 | +0.1 | -.003 |

The intent reading (+.019 on half A, two and a half items of 132) is the largest intent movement in four generations
(G3-7: .762 / .729 / .747 / .784 on SNIPS) and the block is 4,000 intent items, so it is the expected direction; but the
both-halves reading is +.009 (t 1.1), so half B did not confirm it and the amendment's own expectation ("intent maybe
+.01") is the honest size. NLI is the odd one: +.041 on half A with seed SDs of .008 / .010 (t 6.3) but only +.020 on both
halves; fact flips sign between halves (-.017 / +.021). With 68-132 items per family and a 1,500-item set split in two,
half-A-only movements of this size are expected by chance, and no NLI or fact data changed. Nothing here is a lever.
The all-family half-A score .5896 -> .5978 (+.008) and both-halves .5748 -> .5807 (+.006) say the same.

### G4-3 (medium, gains): the injection gain is the absence of the baseline's unstable seeds; suggestive, not established

Per seed, recall-at-95 error: baseline .047 / .022 / .218 / .297; Gen 4 .055 / .055 / .025 / .043. The baseline's s2 / s3
are the seeds whose benign p(true) distribution crosses .5 (95th percentile .516 / .525; benign argmax accuracy .909 /
.814; wording-2 recall at 95 .667 / .360). Every Gen 4 seed has benign p95 <= .520 and recall at 95 >= .90 on every
wording (min .900 / .953 / .960 / .940). Argmax (report-only clause): true-recall .952 / .932 / .972 / .975, benign accuracy
.912 / .973 / .955 / .927, balanced .932-.964 (baseline .875-.965); **no argmax collapse** on any seed.

Whether this is the block's doing: the item bootstrap CI excludes 0 (the four Gen 4 models are better than the four
baseline models on these items), but the seed t is -1.5 because the baseline's SD is .13. Across the twelve prior runs on
r9-family files, six had an injection error above .15 (baseline 2, Gen 2 2, Gen 3 2); Gen 4 has 0 of 4 (p = .06 if the
true rate were one in two). The training trace does not separate the seeds: the train-block recall at 95 reaches 1.0 by
epoch 4-5 on all eight runs, so the instability lives in the eval benign distribution, not in fit. The "seed 3 the
unstable seed" prediction missed for the second generation (G3-5): the record should stop naming a seed. Carry a
pre-registered stability clause into Gen 5 (no seed above .15); a second 0 of 4 would make the reading p = .004.

### G4-4 (medium, confirmation of G3-4): wide_k is the one thing an intent block buys, reproducibly

wide_k -.0228 (CI [-.043, -.007]; seeds .046 / .091 / .068 / .107, so s3 is at the baseline and s0 is far better). By cell
(accuracy, baseline -> Gen 4): near64 .850 -> .894 (t 2.7), random64 .865 -> .894 (t 2.0), near128 .803 -> .856 (t 1.4),
random128 .830 -> .867, near2 .929 -> .954, K <= 32 within .02. Gen 2's intent32 gave -.034 on the same cells and Gen 3
(no intent block) gave it all back (+.005): a 4k dose returns two thirds of the 14k effect. The block holds 196 items at
K 21+ and 1,323 at 6-20, which is where the gain lands. Report-only: wide_k is not a selection family and the cost (G4-1)
rides along with it.

### G4-5 (medium, correction to G3-4): PAWS improved without paws32

PAWS -.0138 (CI [-.021, -.007]; t -2.2), and by gold the shape is the one G3-4 attributed to paws32: gold-false accuracy
.867 -> .897 (+.030), gold-true .870 -> .869. No paraphrase data changed (r9's 3,176 PAWS items are byte-identical). So
half of Gen 2 / Gen 3's -.029 appears with no paws32 at all; the candidates are the 7 % longer schedule (5,752 vs 5,376
steps on the same cosine) or the extra K-rich items shifting the noul prior on the "not paraphrase" side (predicted-true
share .50 -> .48). G3-4's "PAWS is paws32's" is over-stated; paws32's own effect is at most the other half. The amendment
predicted .12-.14 (back to .131): miss on the good side.

### G4-6 (medium, G3-1 follow-up): CondaQA passes only by the pooled floor; the dont_know mass rises without any long-state block, but the length prior survives

condaqa +.0323 against a pooled floor of .0378; the baseline-only floor is .0285 and the record marks the slice
`passed_by_pooled_floor`: Gen 4's own seed spread (.520 / .538 / .586 / .611) widened the floor that it then passed. The
CI [+.012, +.050] excludes 0. dont_know pick share per seed .077 / .090 / .166 / .241 (baseline .032 / .118 / .166 / .019;
Gen 3 .257 / .004 / .645 / .220); mean p(dont_know) .233 vs .186 (Gen 3 .294). Unlike Gen 3, the baseline's length heuristic
is intact: corr(passage length, p(dont_know)) -.16 / -.29 / -.28 / -.29 (baseline -.25 to -.34; Gen 3 -.04 to -.22), pick
share by length quintile .26 -> .10 (baseline .16 -> .03; Gen 3 flat .34 -> .28). Reading: any addition to r9 nudges the
abstain mass (+.05 here, +.11 in Gen 3), but the loss of the length prior is specific to Gen 3's long-state blocks,
which keeps G3-2's naming of musique32 / the long blocks as the condaqa driver alive and un-tested. No training item
carries a dont_know option in either file.

### G4-7 (low, report only): JevBench reads -.02 for the second generation running

.4589 (seeds .494 / .450 / .455 / .437), -.0206 vs the baseline (t -1.6; anchor CI [-.050, +.009] passes). By family
(items): multi_hop .264 -> .181 (18), temporal_numeric .367 -> .250 (15), long_policy .316 -> .263 (19), routing .375 ->
.292 (12), routing_hard .15 -> .10 (5); ordinal .563 -> .604, policy .521 -> .562, tool_selection .979 -> 1.0. Gen 3 read
.4578 with a different family profile (fact -.15, ambiguous +.14), so the two -.02 readings do not share a cause and are
inside the 231-item noise. The .46-.50 band has now missed twice by .001-.002; Gen 5 should pre-register .44-.49.

### G4-8 (low, record): the judge record carries no yes/no reading for the candidate

`judged_g32-4.json` holds `yesno_bal_acc` only for the baseline (.6487); the recipe entry has none, and the same is true
of `judged_g32-3.json` (the Gen 3 audit also computed it from the kernel files). The pre-registered band (.63-.67) is
scoreable only by hand: from `runs/v2gen_g32-4/yesno/*.json` `score_all` = .6307 / .6560 / .6461 / .6516, mean .6461.
`v2_judge_generation.py:837` computes `yesno_bal_acc` for the baseline summary and `:870` reads it per run; the recipe
block should write it too. Not a verdict matter.

### G4-9 (low, procedural): record integrity

- `results.tsv` holds the four runs; `best.json` unchanged since b23bf5f (not promoted); `ratchet_g32-4-intentB.json`
  `times` equal the record's; `G1_stability` PASS with 0 collapses; `rss_jevbench` PASS (301.1 MB); `G1_mean_delta`
  injection PASS (.045 against a .166 limit); `order` 0 flips on every run.
- The data record names sha `b5c86c88`, 61,388 items, base `4c34387c` 57,388 with 29,980 teacher targets, `by_block` with
  `intent_soft: 4000`, `how` legacy 3,940 / gold 60, `tau_from_fold` 1.3197, `calibrate: false`; all consistent with the
  amendment and with Opus P4-10's bit-level reproduction, which this audit did not repeat.
- The amendment's `budget.gpu_h` "about 2.2" matches the 2.18 h of session time; the week's use is 15.7 h of the 25 h
  MayaZ may spend (refresh Sat 2026-11-07 05:30 IST), 9.3 h left.
- The dispatch-record commit (c49ecca) was made after the push and before the first GPU sample; it changed nothing
  pre-registered. Preferable practice: write the dispatch record in a separate file so the amendment has one commit.

### G4-10 (information): what Gen 4 identifies, and the gate v2 critique after the result

What is identified: at 4,000 items on three covered intent templates with p(gold) .949 targets, the block costs +.015 ood
(junk confidence, G4-1), buys -.023 wide_k (G4-4), leaves the selection score, calib-dev and yes/no where they were, and
coincides with a stable injection slice (G4-3) and a small PAWS gain (G4-5). What is not identified: whether any of this
depends on the label recipe. The block's targets differ from the hard r10 lines by TV .02-.08, the 60 teacher-gold
disagreements were held at gold, and the ood effect per item matches Gen 2's hard block. The question the teacher
programme was launched to answer, "do soft LLM-teacher targets on a covered layout behave differently from hard ones",
has not been asked yet: the legacy blend anchored at the .99 gold target makes the teacher nearly irrelevant by
construction (Opus P4-2), which is why the gate v2 decision was low-stakes (P4-3). The result does not validate the
teachers (nothing in it can be traced to teacher quality) and does not refute them. The P4-3 assessment is unchanged:
v2 stays a partly post-hoc gate accepted for a run where the teacher barely mattered; a pre-registered gate v3 is still
required before any run where teacher mass matters. A further constraint the result makes visible: the teacher work
cost about 11 GPU-h for 5,200 items (block + two folds, two teachers, four shifts), so relabelling r9's 29,980 teacher
items is about 60 GPU-h, two and a half weeks of the cap; it is not a Gen 5 candidate on budget grounds alone.

## 4. Prediction scorecard (g32-4.amend.json `predictions`)

| prediction | pre-registered | actual | score |
|---|---|---|---|
| proxy A mean, 4-family | .585-.610 (exp .598) | .6025 | **hit** |
| promotion_2se | not expected | FAIL | **hit** |
| 3-family half A (report only) | .67-.70 (exp .684) | .6892 | **hit** |
| calib-dev mean | .79-.81 (exp .80) | .7994 | **hit** |
| yes/no dev balanced accuracy | .63-.67 (exp .65) | .6461 | **hit** (by hand, G4-8) |
| ood error | .10-.12; zone (.1156, .13] -> (d) | .1206 | band **miss** by .0006; zone and branch **hit** |
| condaqa error | .50-.58, dont_know share reported | .5636; shares .077 / .090 / .166 / .241 | **hit** |
| paws error | .12-.14 (back to .131) | .1172 | **miss** (better by .003) |
| wide_k error | .09-.11 | .0781 | **miss** (better by .012) |
| injection | as the baseline; seed 3 the unstable seed | .0446 (-.101); no unstable seed; s3 second-best | **miss** both halves (better) |
| every Gate 1 floor passes | yes | ood fails | **miss** |
| JevBench | .46-.50 | .4589 | **miss** (low by .001) |
| RSS JevBench path | <= 360 MB | 301.1 MB | **hit** |
| refuting pattern (ood > .13) | — | .1206, not met | not triggered |

Seven hits, six misses. Four of the misses are "better than predicted" on slices the amendment expected to sit at the
baseline (injection, wide_k, PAWS, and the floors clause is the ood band's twin); the two readings that decide anything,
the selection score and the ood zone, were called correctly. The amendment's "small rise at most" on ood was the right
size; its band stopped .0006 short.

## 5. Contamination, leakage, procedure

- The block's 4,000 lines are the audited intent32 lines of the scanned 100k file, retargeted (Opus P4-10 / P4-11:
  0 hits against the 11 protected sets and the independent spot check); nothing new entered the scan boundary and no
  reserved proxy source is in the file (`by_block` shows r9's nine blocks plus `intent_soft`).
- Selection integrity: 4-family half A on both sides; half B unused and unopened; JevBench did not select; the argmax
  clause stayed report-only. The teachers saw only block / fold / fold2 lines (P4-11).
- Nothing here changes the verdict.

## 6. Recommendation for Generation 5

Budget: 9.3 GPU-h left this week (25 h cap, 15.7 used, refresh Sat 2026-11-07 05:30 IST); a four-seed generation on two
2xT4 kernels costs 2.2 h. The options the engineer listed, weighed:

| option | GPU-h | what it would identify | verdict |
|---|---|---|---|
| r9 + intent_soft at a smaller dose (2k) | 2.2 | a dose curve; expected ood +.008, under the .010 floor, unmeasurable at 4 seeds | no |
| intent_soft + an ood-block tweak | 2.2 + build | two changes against the incumbent; r9's ood block (2,000 items, 1,330 with a none option) did not stop Gen 2 or Gen 4 | no |
| teacher ensemble relabelling r9 | ~60 teacher-h + 2.2 | the soft lever, but needs gate v3 first, the tau-2 blend would sharpen r9 (P4-2), and it is 2.5 weeks of cap | not this week; not before the label-type question is answered |
| soup of g32-1 and g32-4 seeds | 0 (CPU evals on Kaggle CPU) | a selection tactic, not a data finding; cross-recipe soups are outside the roadmap's in-recipe greedy soups | side job only, own pre-registration, never the generation |
| r9 + musique32 (Fable Gen 3 rec) | 2.2 | names Gen 3's condaqa driver (G4-6 keeps it open) and keeps the only block that paid for itself | second step this week if the first finishes |

**Recommendation: Generation 5 = `intentC`, the same 4,000 block lines with genuinely soft teacher-only targets.** One
change against the incumbent (the training file: r9 byte-identical + the block retargeted), no new items, no new scan,
no teacher GPU (the readings exist in `runs/teacher32/{qwen,mistral}_block`), a CPU rebuild on a Kaggle CPU notebook
(environment rule), 2.2 GPU-h, two 2xT4 kernels as Gen 4. Targets: `softmax(z_ens / tau_soft)` with `tau_soft` fitted on
the block so that mean p(gold) equals r9's own teacher-choice softness (.72; `report_train_r12_intentB.json`
`r9_teacher_choice_p_gold_mean`), gold kept on top by the .15 margin as in arm B (items where it is not: the current
gold-smoothed target, as the 60 now), no alpha blend with the .99 anchor. `tau_soft` is a softness knob, not a calibration
(the calibrated tau is 1.32; at `tau_soft` the targets are deliberately under-confident relative to the teachers'
.955 accuracy, exactly as r9's 17M-teacher items are): say so in the pre-registration. The builder needs a `--tau`
override (`scripts/build_intent_soft_mix.py` takes the gate's tau only); `letters.target(..., "A")` already produces pure
teacher targets, so the change is small and outside the judge path.

Why this one: it is the paired complement of Gen 4. Baseline = zero dose, Gen 4 = 4k at p(gold) .949, Gen 5 = the same
4k items, templates and order at p(gold) about .72. Three points on the label axis at a fixed dose identify label type,
which is the one question the teacher programme exists to answer and which must be answered before anyone spends
60 GPU-h relabelling r9. Either outcome ends a line: if the ood cost vanishes, the label recipe is the lever and the
r9 relabel becomes worth planning (with gate v3 and a multi-week budget); if the ood cost repeats, no intent block at any
label recipe can pass Gate 1 at 32M and the intent-block line closes with two generations of evidence.

Pre-register (before any GPU; commit at least 10 min before the push; dispatch record in its own file):
- Block: 4,000 lines, ids and order identical to `intent_soft/block.jsonl`; `tau_soft` value, block mean p(gold)
  (target .72 +/- .02), p(gold) quantiles, mean TV to the hard r10 targets by bucket (expected about .25-.35) and to the
  Gen 4 targets; `how` counts; file sha; `by_block` in every copy of the data report; data version Ready before the push.
- Selection 4-family half A .585-.610 (expected .600): no promotion; 3-family report-only .67-.70; per-family half A and
  both halves reported (intent, nli, fact side by side with Gen 4's, G4-2).
- calib-dev .790-.810 (expected .800). The block's templates are r9's base intent templates trained at .54-.70, so
  matching softness is not expected to cost; calib-dev < .790 refutes "soft is safe" on a covered layout.
- The decisive reading, ood, with three pre-named branches: (i) recipe mean <= .1156 **and** block-source junk-confidence
  (banking77 / clinc150 / massive, 332 off-topic items) <= the baseline's .206: the label recipe removes the dose cost
  -> Gen 6 plans the soft relabel (gate v3 first, budget across weeks); (ii) mean in (.1156, .13] with Gen 4's pattern
  (clinc150 junk >= .75, mean max-prob on off-topic >= .32): the dose, not the label -> no further intent block at any
  label recipe; (iii) > .13: the refuting pattern, same reading as (ii) with a larger dose effect. Report typed_decisions'
  34 junk items separately (baseline seed SD .22; G4-1) and the mean max-prob on off-topic items next to the thresholded
  error (seed SD .007, the sensitive reading).
- wide_k .07-.10 (the K effect expected again: near64 / random64 accuracy >= baseline + .03); injection: recipe mean
  <= .10 **and** no seed above .15 (tests G4-3; a second 0 of 4 is p = .004 under a one-in-two rate), argmax true-recall
  and benign accuracy per seed, no seed named in advance; condaqa .50-.58 with per-seed dont_know share <= .25 and the
  length-prior correlation reported (G4-6); paws .11-.14 (G4-5: the gain may recur without paraphrase data); needle and
  noise inside their floors; yes/no .63-.67 (written by the judge, G4-8); JevBench .44-.49 (G4-7); RSS <= 360 MB.
- Partition, first match: (a) promotion_2se PASS with every criterion (not expected); (c) ood > .13; (d) a floor fails
  without (c): per-suite reading with the ood branches above; (b) every floor and criterion passes, calib-dev and the
  anchor hold: "4k soft teacher-only intent targets cost no floor at this dose", and only with branch (i) is it a
  label-type finding; (e) anything else.
- Report-only: the Gen 4 arm is the comparison of record (same items); the difference Gen 5 - Gen 4 on ood, wide_k,
  calib-dev and the intent family, with seed t, is the label-type reading.

If Gen 5 finishes with about 7 h of the week left, run r9 + musique32 as pre-registered in the Gen 3 audit §6 (with the
length-prior correlation and dont_know share added per G4-6): it is the other open attribution, it costs the same 2.2 h,
and the two runs do not interact.
