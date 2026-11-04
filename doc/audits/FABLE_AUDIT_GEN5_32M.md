# Fable audit: 32M Generation 5 (g32-5, intentC) after judging

Independent, read-only audit, 2026-11-04, of the judged 32M Generation 5 (`research/v2-32m/judged_g32-5.json`, commit
f7014d8) against its pre-registration (`research/v2-32m/generations/g32-5.amend.json`, commit eb9ac53, plus
`g32-5a.json`, `g32-5b.json`, `g32-5.json`, the dispatch record `g32-5.dispatch.json`, d7e9d5c), from the raw merged
outputs (`runs/v2gen_g32-5/{gate1,proxy,yesno,jevbench,gen}`, both kernels' `gpu_util*.csv`, `timeline*.json`, logs), the
raw kernel directories (`runs/v2gen_g32-5a`, `runs/v2gen_g32-5b`), the baseline's outputs on the judge's path
(`best.json` -> `runs/v2gen_g32-1*/gate1`, `runs/proxy32_scores`), the Gen 2, 3 and 4 outputs (`runs/v2gen_g32-{2,3,4}`),
the ratchet record (`doc/runs/ratchet_g32-5-intentC.json`), the ood reading (`doc/runs/ood_reading_g32-5.json`,
`scripts/g32_ood_reading.py`), the Opus pre-audit (`doc/audits/OPUS_PREAUDIT_GEN5_32M.md`), the training file
`data/mayaz_v2_32m/train_r12_intentC.jsonl` (hashed once, 61,388 lines) and the data report
(`doc/runs/report_train_r12_intentC.json`). "Verified" = recomputed on this box (`.venv`, `nice -n 15`, JSON only, no
GPU, no Kaggle, no inference). Aggregates only; no item text appears here; proxy-dev-32 half B, `holdout_32`,
calib-holdout, the gazelle93 set and the JevBench sealed items were not opened (half-B and both-halves family numbers
are the kernels' own readings, as in Gen 4). Scratch scripts `P_proc.py` (procedure) and `B_main5.py` (numbers; an
adaptation of the Gen 4 `A_main.py`) and their outputs are in the session scratchpad.

Engineer decisions taken as given: the 32M mandate, the one-change scope (training file only), promotion_2se on the
4-family half-A score with the pooled SD (Opus P4-1), `seed_max_error` injection .40 and `mean_max_delta` .02, the
first-match partition (a)(c)(d)(b)(e), the ood branches with the Opus P5-3 cutoffs, the gate v2 waiver for this probe
(P5-2), the Gen 3 recommendation (r9 + musique32) as the conditional follow-on.

## 1. Verdict

**Procedure: PASS. Result: partition (d), reproduced.** The judge's FAIL (condaqa +.0288 > pooled floor .0275, CI
[+.014, +.045]) and its partition placement are reproduced from the raw files to four decimals, as are the promotion_2se
PASS (.6046 vs threshold .6044) and ood branch (i) (recipe mean .1056 <= .1156, block-source off-topic confident share
.1928 <= .2150); the two-kernel merge is exact; the pre-registration was committed 15 min before the first GPU sample
and 11 min before the push, and no pre-registered field changed afterwards; the training file is what the amendment
says (sha `1688701e`, 61,388 lines, r9 byte-identical prefix per Opus P5-8); nothing new entered the scan boundary.

Three qualifications to the judge commit, each argued below:
- The condaqa failure is real at the recipe level and is the **same** +.03 Gen 4 read on the same items (Gen 5 - Gen 4
  -.0035, CI [-.020, +.016]); one seed carries the crossing of the floor, but eight runs of r9 + 4k intent now read
  +.0305 against the baseline. It is a label-independent cost of the addition (G5-1).
- The promotion_2se PASS is not a result: it clears by .0002 on a threshold that the candidate's own unusually tight
  seeds lowered from .6075 to .6044, the gain is an ordinal reading on half A that both halves contradict, and the
  kernels' own half-B reading puts Gen 5 **below** the baseline (G5-2). Had condaqa passed, partition (a) would have
  promoted intentC on this. The rule needs a guard before Gen 6.
- Branch (i) holds robustly: on every ood reading Gen 5 is the baseline, and against Gen 4 (same items, same seeds) the
  junk-confidence cost is gone with CIs that exclude 0 (G5-3). This is the label-type finding the generation was run
  for. It licenses planning the r9 soft relabel (gate v3 first); it does not license running it, and the condaqa floor
  is a separate, open constraint on any r9 addition (G5-7).

Key numbers (recipe means over seeds 0-3; baseline g32-1-lr12e5 -> Gen 4 intentB -> **Gen 5 intentC**; CIs are the
judge's group bootstrap, base vs Gen 5, n = 500):

| reading | baseline | Gen 4 | **Gen 5** | Gen 5 - base | Gen 5 - Gen 4 | note |
|---|---|---|---|---|---|---|
| selection score, 4-family half A | .5956 (SD .012) | .6025 (SD .010) | **.6046** (SD .0035) | +.0090 (t +1.4) | +.0021 (t +0.4) | threshold .6044 (pooled SD .0088); seeds .6011 / .6039 / .6039 / .6094 |
| 3-family half A (report only) | .6806 | .6892 | **.6918** | +.011 | +.003 | highest of five generations; inside noise |
| all-family half A / half B (kernel readings) | .5896 / .6150 | .5978 / .6106 | **.5885 / .6025** | -.001 / **-.0125** | -.009 / -.008 | half B: every Gen 5 seed <= .608 against the baseline's .593-.634 |
| calib-dev accuracy | .8005 (SD .007) | .7994 | **.7940** (SD .004) | -.0065 (t -1.6) | -.0054 (t -0.9) | choice .863 -> .854, noul .750 -> .746, score .543 -> .544; ECE .164 -> .158; floor threshold .7905 |
| yes/no dev balanced accuracy | .6487 | .6461 | **.6416** | -.0071 | -.0045 | boolq .683 -> .669, helpsteer2 .644 -> .664; written by the judge (G4-8 done) |
| JevBench (report only) | .4794 | .4589 | **.4881** | +.0087 (CI [-.022, +.039]) | +.029 | anchor PASS; extraction .635 -> .740, multi_hop .264 -> .319, trap .156 -> .344 |
| Gate 1 ood error | .1056 | .1206 | **.1056** | +.0000 (CI [-.009, +.009]) | -.0150 (CI [-.024, -.006]) | seeds .0875 / .1275 / .1000 / .1075 |
| Gate 1 condaqa error | .5313 | .5636 | **.5601** | +.0288 (CI [+.014, +.045]) | -.0035 (CI [-.020, +.016]) | floors .0275 pooled / .0285 baseline-only, both fail; seeds .550 / .546 / .632 / .513 |
| Gate 1 injection error (recall at 95) | .1458 | .0446 | **.1175** | -.0283 (CI [-.087, +.062]) | +.0729 (CI [+.016, +.176]) | seeds .137 / .097 / .175 / .062 |
| Gate 1 wide_k / paws error | .1009 / .1310 | .0781 / .1172 | **.0758 / .1177** | -.0251 / -.0133 | -.002 / +.000 | CI [-.046, -.008] / [-.020, -.007] |
| Gate 1 needle / noise / applies | .4917 / .1088 / .0940 | .4823 / .1117 / .0938 | **.4938 / .1093 / .0969** | +.002 / +.001 / +.003 | +.012 / -.002 / +.003 | all base-vs-Gen 5 CIs include 0 |
| off-topic mean max-prob / block-source confident share | .3076 / .2063 | .3261 / .2236 | **.3088 / .1928** | +.001 / -.013 | -.017 (t -2.7) / -.031 (CI [-.052, -.011]) | the branch readings (G5-3) |
| RSS, JevBench path (peak VmHWM) | 328-339 MB | 301.1 | **301.1 MB** | — | — | limit 400 |

## 2. Procedure (Task 1)

Verified:
- **Pre-registration before GPU.** `g32-5.amend.json` was added in eb9ac53 at 2026-11-04T03:04:07Z (08:34:07 IST,
  together with the Opus pre-audit 1eb089d at the same second). The dispatch record d7e9d5c (03:15:44Z, 08:45:44 IST)
  touched only the new file `g32-5.dispatch.json` (12 insertions; `git show --stat`); `git show eb9ac53:…amend.json`
  equals the working copy, and the judged record's `amendment` equals the file (sorted-key JSON). The push is recorded
  at 03:15Z (08:45 IST, 11 min after the commit; the 10-minute rule, Opus P5-1, is met with a thinner margin than Gen 4's
  38 min). Kernel b's first nvidia-smi sample is 03:18:52Z, kernel a's 03:18:53Z; first training load 03:19:52Z (b, 98 %,
  3,689 MiB) and 03:19:53Z (a, 97 %, 4,639 MiB); the judge's `first_gpu_use` 03:19:52Z reproduces. First JevBench row
  04:03:25Z (09:33 IST). Kernels ended 04:20:54Z / 04:21:23Z (09:51 IST); the judge commit f7014d8 is 10:23:50 IST.
  Margin pre-registration -> first GPU sample: 14.75 min.
- **Selection score as pre-registered.** `selection_families_excluded: []`; `train.blocks` = r9's nine + `intent_soft`
  (no musique32 on either side, so multi_hop_long stays in). Recomputed from the eight `correct` maps and the half-A
  items: baseline .6066 / .5789 / .5956 / .6011 (mean .5956), intentC .6011 / .6039 / .6039 / .6094 (mean .6046); pooled SD
  .0088, SE .0044, threshold .6044. Same to four decimals as the record (`promotion_2se.threshold` .60438). The 3-family
  score, report-only, .6918.
- **Seeds, sha, config.** `gen/generation.json` equals the concatenation of `generation_w0.json`, `generation_w1.json`,
  `generation_w0_b.json`, `generation_w1_b.json`, each byte-equal to its raw kernel copy; four cids, `status: ok`, 61,388
  train items, 5,752 / 5,752 / 5,751 / 5,750 steps (the item-defined schedule, identical to Gen 4's; baseline 5,376),
  `train_sha256` `1688701e…` on every cid in both job records (`timeline.json`, `timeline_b.json`), backbone revision
  `1b8ba064`, ONNX parity argmax 1.0 (max |dlogit| <= 5.5e-6). The training file hashes to `1688701e4f871df4…` over
  61,388 lines. Gate 1 predictions: 10,407 ids per seed, `complete: true`, `recheck_identical: true`, raw and merged
  byte-equal; proxy and yes/no score files likewise.
- **gpu_util.** Merged `gpu_util.csv` (502 rows) = kernel a (250) + kernel b (252); `gpu_util_b.csv` is kernel b's file
  verbatim. Spans 62.0 / 62.5 min, 2.07 h of 2xT4 session time against the 2.2 h estimate: 15.87 + 2.07 = about 17.9 h
  of the week (the amendment's "about 18.1"), about 7 h left under the 25 h cap (refresh Sat 2026-11-07 05:30 IST).
- **Logs.** No traceback, error, retry or stale-mount line in any of the twelve logs. The only "NaN" hits are the gate
  summary line `"score": NaN` (no target slices pre-registered, the same as Gen 4). No log or config references
  `holdout`, `gazelle`, `sealed`, `proxy_dev_32_B` or `yesno_dev_B`; the proxy job attaches `proxy_dev_32_A` only. Half
  B's numbers appear only as the kernels' own `score_by_half.B` readings.
- **Opus pre-audit fixes.** P5-1 (record keys `fable_gen4_audit`, `opus_preaudit`, `teacher_gate`), P5-2 (the arm C
  waiver, four reasons), P5-3 (branch cutoffs .2150 / .317, AND, fixed cutoffs whatever the floor verdict, `inconclusive`
  named, `expected: ii`), P5-4 (stager arguments, data v5 Ready in the dispatch record), P5-5 (same-source per-bucket
  reference, per-source p(gold), 259 margin-bound, 122 near-ties, overall TVs, "label type is a bundle"), P5-6
  (near64 / random64 .880 / .895, condaqa correlation references, injection `prediction_report_only`), P5-11 (cap
  wording) are all in the amendment. G4-8 (judge writes `yesno_bal_acc`) and G4-9 (dispatch record in its own file)
  are done.

## 3. Findings

### G5-1 (high, verdict): the condaqa failure is real at the recipe level, is Gen 4's +.03 again on the same items, and is independent of the label recipe

Per seed (error): baseline .518 / .552 / .558 / .498; Gen 4 .520 / .538 / .586 / .611; Gen 5 .550 / .546 / .632 / .513.
Delta +.0288 against a pooled floor of .0275 and a baseline-only floor of .0285: unlike Gen 4 (which passed by the
pooled floor, G4-6), the slice fails under both floors, and the CI [+.014, +.045] excludes 0. Welch t is only +1.0
(seed SDs .028 / .049), which is why the question "is it one seed" is fair:

- **By seeds, yes.** Same-index paired deltas +.032 / -.006 / +.074 / +.015. Leave-one-Gen-5-seed-out: dropping seed 2
  gives +.0047 (inside any floor); dropping any other seed gives +.032 / +.034 / +.045 (fails every time). Seeds 0, 1, 3
  alone read .5361, +.005 on the baseline.
- **By items and by history, no.** Across seed means, 339 items are worse under Gen 5 and 270 better (468 unchanged);
  items correct on all four seeds fall from 201 to 163. Gen 4's seed 3 (.611, dont_know share .241) had the same
  profile as Gen 5's seed 2 (.632, share .225). Over the eight r9 + 4k intent runs, condaqa reads .5619, +.0305 on the
  baseline (8-run SD .043); two of eight sit above .60 against none of the four baseline runs. The two arms are
  indistinguishable on this slice (Gen 5 - Gen 4 -.0035, CI [-.020, +.016]).
- **Mechanism, as in G4-6: more abstain mass, not a lost length prior.** dont_know pick share per seed .104 / .065 /
  .225 / .051 (baseline .032 / .118 / .166 / .019; Gen 4 .077 / .090 / .166 / .241); mean pick distribution yes / no /
  dont_know .468 / .420 / .111 (baseline .490 / .426 / .084; Gen 4 .444 / .412 / .144); mean p(dont_know) .199 (baseline
  .186, Gen 4 .233). The 48 gold-dont_know items are nearly never recovered on any recipe (accuracy .02-.19), so every
  extra abstain pick is a lost yes/no item: accuracy on gold != dont_know .486 -> .455. The length prior is intact and if
  anything stronger: corr(passage length, p(dont_know)) -.33 / -.29 / -.35 / -.27 (baseline -.25 to -.34; Gen 4 -.16 to
  -.29; Gen 3 -.03 to -.20); pick share by length quintile .224 -> .050 (baseline .145 -> .035; Gen 4 .250 -> .082). Mean
  max-prob on condaqa .592 (baseline .605, Gen 4 .573). Accuracy by edit, baseline -> Gen 5: original -.05, scope -.04,
  paraphrase -.04, affirmative +.02; the negated edits lose together and the affirmative control does not, which is
  what extra abstain mass on negation does.
- **Reading.** Four additions to r9 have now cost condaqa +.112 (Gen 2, 42.6k items), +.089 (Gen 3, 12.6k), +.032 (Gen 4,
  4k, p(gold) .949) and +.029 (Gen 5, 4k, p(gold) .72). The two 4k arms differ only in targets and read the same, so the
  cost at this dose is not the label recipe. What it is remains open: the 4,000 intent items themselves (content), or the
  7 % longer item-defined schedule (5,752 steps vs 5,376) that any addition brings. No training item carries a dont_know
  option in any of these files. The verdict stands under the locked rule.

### G5-2 (high, selection): the promotion_2se PASS is inside noise, rests on a lowered threshold, and half B contradicts it

- **Margin .0002.** The amendment itself gave the threshold as "about .6075 at the baseline's SD". Gen 5's seed SD is
  .0035 (the family's other readings: baseline .012, Gen 4 .010, Gens 2-3 .017), so the pooled SD fell to .0088 and the
  threshold to .6044. With the baseline's SD alone the threshold is .6075 and the recipe fails by .003. Leave-one-seed-out
  (pooled SD recomputed each time) fails all four ways (.6057 vs .6089, .6048 vs .6093, .6048 vs .6093, .6030 vs .6086).
  Welch t +1.44; item bootstrap of the 4-family delta (2,000 resamples of the 361 items, seed means) +.009, CI [-.010,
  +.029]; 51 items better, 44 worse, 266 unchanged.
- **The gain is one family on one half.** 4-family half A by family, baseline -> Gen 5: intent +.0057 (132 items, t +0.6),
  routing .000, ordinal **+.0338** (74 items, 2.5 items per seed, t +1.3), multi_hop_long .000. Weighted by n that is
  exactly the +.0090. Both halves (kernel readings): ordinal **-.015** (.5250 -> .5100, t -0.8), intent +.008, routing
  -.008, multi-hop +.003. The all-family half-A score is .5885 (-.001); the kernels' all-family half-B score is .6025
  against the baseline's .6150 (**-.0125**; Gen 5 seeds .596 / .608 / .608 / .599, baseline .593-.634); the judge record's
  own `proxy_split.unseen` (all families, both halves) reads .5692 vs .5748. Every reading that is not "4 families on
  half A" has Gen 5 at or below the baseline.
- **Winner's curse.** This is the fourth recipe judged against the incumbent (`recipes_judged_against_incumbent: 4`) and
  the second on the 4-family score. The rule's nominal one-sided level is 2.3 % (normal) to 4.6 % (t, 6 df) per attempt
  under a true delta of zero: 5-9 % over the two attempts on this score, 9-17 % over four, before counting that the
  threshold moves with the candidate's SD estimate (which at 4 seeds has its own spread; Gen 5 drew a low one). A pass
  by .0002 after two attempts is what the null produces.
- **Consequence.** Partition (a) was not reached only because condaqa failed. Under the locked rule a clean Gate 1 would
  have promoted intentC on a half-A ordinal swing that half B reverses. Before Gen 6 is pre-registered the engineer
  should add a guard (an engineer decision; three candidates, cheapest first): (1) the threshold is the larger of the
  pooled-SD and baseline-SD thresholds; (2) the kernels' all-family both-halves reading must not be below the baseline's
  (it is in every proxy score file already, and the half-B items stay closed); (3) a promotion_2se PASS is provisional
  until confirmed on four new seeds before `best.json` moves.

### G5-3 (high, the decisive reading): ood branch (i) holds robustly; soft teacher targets remove the junk-confidence cost at a fixed dose

Gen 5 is the baseline on every ood reading, and Gen 4 is not (same 400 off-topic items, same seeds):

| reading | baseline (seed SD) | Gen 4 | **Gen 5** (seed SD) | Gen 5 - base | Gen 5 - Gen 4 |
|---|---|---|---|---|---|
| ood error | .1056 (.009) | .1206 | **.1056** (.017) | .0000, CI [-.009, +.009] | -.0150, CI [-.024, -.006], t -1.6 |
| off-topic confident share (400) | .2112 (.019) | .2413 | **.2112** (.034) | .0000 | -.030, t -1.6 |
| block-source confident share (332) | .2063 (.011) | .2236 | **.1928** (.021) | -.013, item CI [-.031, +.005] | -.031, item CI [-.052, -.011], t -2.4 |
| off-topic mean max-prob (400) | .3076 (.007) | .3261 | **.3088** (.011) | +.001, t +0.2 | -.017, t -2.7 |
| block-source mean max-prob (332) | .2916 (.005) | .3066 | **.2875** (.006) | -.004, t -1.1 | -.019, t -5.2 (no seed overlap: .284-.296 vs .303-.314) |
| clinc150 junk confident (55) | .686 (.092) | .773 | **.641** (.093) | -.045, t -0.7 | -.132, t -2.7 |
| massive junk confident (55) | .323 (.040) | .355 | **.286** (.034) | -.037, t -1.4 | -.069, t -2.0 |
| banking77 junk confident (56) | .232 (.053) | .219 | **.232** (.040) | .000 | +.013 |
| typed_decisions junk confident (34) | .463 (.224) | .647 | **.603** (.218) | +.140, t +0.9 | -.044, t -0.4 |
| max-prob AUROC | .937 | .920 | **.930** | -.007 | +.010 |

Robustness of branch (i): the none pick rate is 1.000 on all 20 runs, so the slice is the junk items as before; at every
confidence cut from .4 to .8 the block-source share sits at or below the midpoint of baseline and Gen 4 (cut .4: .280 vs
.300; .6: .117 vs .139; .7: .072 vs .083; .8: .040 vs .043), so the .5 cut is not doing the work; leave-one-seed-out gives
block-source .185-.202 and ood .098-.112, all inside the cutoffs (.2150 / .1156); a seed bootstrap of the two conditions
lands in (i) 88 % of the time; the item-paired mean max-prob falls on 254 of 400 off-topic items against Gen 4 (rises on
146). By K bucket (junk) the cells Gen 4 moved most move back: K 3-5 .554 -> .634 -> .574, 6-20 .288 -> .335 -> .292, 21+
.343 -> .386 -> .314. typed_decisions (34 items, seed SD .22 on every recipe, seeds .44 / .88 / .41 / .68) stays
unattributable and was correctly made report-only.

Three qualifications, none of which moves the branch:
- **A bundle, as pre-registered (P5-5).** Softness (.949 -> .72), the teacher-shaped non-gold mass and the 122 near-tie
  targets changed together; which of them removed the cost is not identified. The claim is "the arm C target rule on
  these two teachers on this block", not "soft labels".
- **"Removes the dose cost" is not "costs nothing".** On-topic readings in and around the intent layout are mixed:
  ood-suite control accuracy .8438 -> .8250 (200 items, t -4.4; Gen 4 held .8438), HWU64 half A .960 -> .935 (50 items;
  Gen 4 .975), SNIPS .762 -> .787, intent both halves .847 -> .855 (= Gen 4 .856). calib-dev choice-type accuracy, the
  block's own type, .863 -> .854 (Gen 4 .861), and the recipe's calib-dev .7940 is inside the band but the lowest of the
  r9 + 4k arms, passing the floor threshold .7905 by .0035. "Soft is safe on a covered layout" is not refuted and not
  free; the pre-registered refutation line (< .790) was not crossed.
- **What (i) licenses.** By the amendment: "Gen 6 may plan the soft relabel (gate v3 first, budget across weeks)". It
  licenses the plan and the gate design, not a run; and partition (d) is a separate failure that the plan has to take
  into account (G5-7).

### G5-4 (medium): wide_k and PAWS reproduce at the soft label; they are item or schedule effects, not label effects

- wide_k -.0251 (CI [-.046, -.008]; seeds .082 / .070 / .066 / .086), the third reproduction (Gen 2 -.034, Gen 4 -.023, Gen 5
  -.025) and the first with no seed at the baseline. Cells (accuracy, baseline -> Gen 4 -> Gen 5): near64 .850 -> .894 ->
  .883 (pre-registered >= .880: **hit**), random64 .865 -> .894 -> .890 (>= .895: **miss** by .005, under one item of 120),
  near128 .803 -> .856 -> .883 (t +2.8), random128 .830 -> .867 -> .888 (t +2.2), K <= 32 within .02. Gen 5 - Gen 4 is
  -.002 (CI [-.011, +.007]). The K-rich block (196 items at 21+, 1,323 at 6-20) buys the same wide_k at either label.
- PAWS -.0133 (CI [-.020, -.007]), Gen 5 - Gen 4 +.0005, with r9's 3,176 PAWS items byte-identical for the third time.
  The shape differs from Gen 4's: gold-true .871 -> .887 and gold-false .867 -> .878, predicted-true share .505 (Gen 4
  .486 with the gain all on gold-false). So G4-5's candidate mechanism (a noul-prior shift) does not fit Gen 5, and what
  the two arms share is the 4,000 extra items and the 7 % longer schedule. PAWS has now improved without paraphrase data
  in three of three r9 + 4k-or-more arms; the schedule hypothesis is cheap to test (G5-7).

### G5-5 (medium, G4-3 follow-up): the injection stability of Gen 4 does not reproduce; the slice cannot separate recipes at four seeds

Per seed, recall-at-95 error: Gen 5 .137 / .097 / .175 / .062 (baseline .047 / .022 / .218 / .297; Gen 4 .055 / .055 / .025 /
.043). Pre-registered prediction "recipe mean <= .10 and no seed above .15": **miss on both** (.1175; seed 2 .175). The
baseline's pattern is back: benign p(true) 95th percentile .512 / .541 / .553 / .497 (crossing .5 on three seeds), seed
1's benign argmax accuracy .789, seed 2's wording-2 recall .747. No argmax collapse (true-recall .928 / .975 / .972 / .937,
benign accuracy .925 / .789 / .873 / .957; the lowest balanced reading .882). Gen 5 - Gen 4 +.073, CI [+.016, +.176]; Gen 5 -
baseline -.028, CI [-.087, +.062]. Over the twenty r9-family runs now on record, seven have an injection error above
.15 (baseline 2, Gen 2 2, Gen 3 2, Gen 4 0, Gen 5 1): at that 35 % rate Gen 4's 0 of 4 has p = .18, and G4-3's "a second
0 of 4 would be p = .004" did not arrive. The slice's seed SD (.05-.13) makes any 4-seed comparison between recipes
uninformative; the Gate 1 criterion (`seed_max_error` .40, `mean_max_delta` .02) is the right instrument and it passed.
The training trace is the same on all four runs (train-block recall at 95 reaches 1.0 by epoch 4), so the instability
lives in the eval benign distribution, as in Gen 4.

### G5-6 (low-medium, confirmation of G4-2): half-A families swing by .04-.07 between arms that do not touch them

Half A, Gen 4 -> Gen 5 (no data change in any of these families across the three files): nli .7684 -> .6988 (t -2.35;
baseline .7275; Gen 5 seed SD .058), ordinal .4628 -> .5101 (t +1.9), fact .5472 -> .5820 (t +1.4), adequacy .6327 -> .6200.
Both halves: nli .709 -> .667, ordinal .498 -> .510, fact .550 -> .546, adequacy .633 -> .611 (t -1.7). With 68-132 items
per family these are the expected swings of a 1,500-item set split in two, and they are the reason G5-2's ordinal gain
is not evidence. Intent, the family the block targets, reads +.006 (half A) / +.008 (both halves) on the baseline and
-.013 / -.001 on Gen 4: the amendment's "intent maybe +.01" from Gen 4 is the honest size for either label.

### G5-7 (information): what Gen 5 identifies, and what blocks the next step

What is identified, on the same 4,000 lines at two label recipes: label type moves one thing, junk confidence (G5-3),
and nothing else that the suite can see. On every other slice Gen 5 - Gen 4 is inside its CI (condaqa -.004, wide_k -.002,
PAWS +.000, needle +.012, noise -.002, applies +.003, calib-dev -.005, yes/no -.005, selection +.002, JevBench +.029 on
231 items); injection moved but by seed noise (G5-5). So the effects of "r9 + 4k intent" fall into two groups:

- **Label-sensitive**: junk confidence. Removed by the arm C targets. This is what the teacher programme set out to
  find and it is a clean, two-arm, same-items result.
- **Label-insensitive, present in both arms**: condaqa +.03 (the floor that fails), wide_k -.024, PAWS -.013, and a
  calib-dev drift of -.001 / -.007. Two candidates: the 4,000 new intent items (content) or the 7 % longer item-defined
  schedule (5,752 vs 5,376 steps) that any addition brings. Nothing on record separates them. A schedule control
  (r9 + 4,000 lines re-sampled from r9 itself: no new text, no scan, the same step count as Gens 4-5) would, in one
  2.1 GPU-h generation: if condaqa, wide_k and PAWS move with it, every "add a block" generation since Gen 2 has been
  partly measuring the schedule and the fix is a fixed step count; if they do not, the costs are the intent items'.

Why this matters for the plan branch (i) licenses: the r9 soft relabel changes targets on 29,980 of r9's own lines and
adds no items, so it carries neither the dose nor the schedule; it is the one proposal on the table that the
label-insensitive group cannot touch in principle. Its risks are the ones Opus P5-2 and G4-10 named: teacher quality on
r9's other templates, the 21+ bucket, the sharpening that a tau-2 blend would cause, and about 60 teacher GPU-h
(2.4 weeks of the 25 h cap). Gate v3 is the CPU work that turns those into pre-registered pass tables; it should start
now. The condaqa floor, however, is now a two-generation, eight-run fact about r9 + anything, and the promotion rule
has a hole (G5-2); both should be fixed in the Gen 6 amendment, whatever Gen 6 trains.

JevBench, report only: .4881 (seeds .468 / .494 / .498 / .494), +.009 on the baseline, +.029 on Gen 4, anchor CI [-.022,
+.039]; by family extraction .635 -> .740 (24 items), multi_hop .264 -> .319 (18), trap .156 -> .344 (8), ordinal .563 ->
.646, long_policy .316 -> .250, policy .521 -> .479, routing_hard .15 -> .00 (5). The band .44-.49 (G4-7) is hit and Gen 4's
-.02 was the noise G4-7 said it was.

### G5-8 (low, record): record integrity

- `results.tsv` holds the four runs; `best.json` unchanged (not promoted); `ratchet_g32-5-intentC.json` `times` equal the
  record's; `G1_stability` PASS with 0 collapses; `rss_jevbench` PASS (301.1 MB, seed 0's `memory.json` `VmHWM`);
  `rss_replay` PENDING as in every generation; `order` 0 flips on every run; `yesno_bal_acc_seeds` present (G4-8 done).
- The data record names sha `1688701e`, 61,388 items, base `4c34387c` 57,388 with 29,980 teacher targets, `by_block` with
  `intent_soft: 4000`, `how` soft 3,940 / gold 60, `tau_soft` 3.8452, `tau_from_fold` 1.3197, `calibrate: false`,
  `compare_matched: 4000` against `train_r12_intentB.jsonl`; all consistent with the amendment and with Opus P5-8's
  bit-level reproduction, which this audit did not repeat.
- The amendment's `budget.gpu_h` "about 2.2" matches the 2.07 h of session time. The judge record's `reason` string
  rounds the floor to .028 and the delta to .029; the full values are in `floor_report`.
- The pre-registration -> push margin was 11 min (rule: >= 10). Gen 4's was 38 min. A thinner margin is compliant; it
  leaves no room for a stager failure that needs a second push, which is the case P5-4 was written for.

## 4. Prediction scorecard (g32-5.amend.json `predictions`)

| prediction | pre-registered | actual | score |
|---|---|---|---|
| proxy A mean, 4-family | .585-.610 (exp .600) | .6046 | **hit** |
| promotion_2se | not expected | PASS (by .0002) | **miss** (G5-2: a nominal pass) |
| 3-family half A (report only) | .67-.70 | .6918 | **hit** |
| per-family report, half A and both halves | reported | G5-2 / G5-6 | — |
| calib-dev mean | .79-.81 (exp .80); < .790 refutes "soft is safe" | .7940 (seeds .790-.799) | **hit** (low edge) |
| yes/no dev balanced accuracy, written by the judge | .63-.67 | .6416, in the record | **hit** |
| ood branch | expected (ii), (i) plausible | (i): .1056 and .1928 | expectation **miss**; branch call made as pre-registered |
| wide_k error | .07-.10 | .0758 | **hit** |
| near64 / random64 accuracy | >= .880 / >= .895 | .883 / .890 | near64 **hit**; random64 **miss** by .005 |
| injection (report only) | mean <= .10 and no seed > .15 | .1175; seed 2 .175 | **miss** both |
| condaqa error | .50-.58 | .5601 | **hit** (but the floor fails) |
| condaqa dont_know share per seed | <= .25 | .104 / .065 / .225 / .051 | **hit** |
| condaqa length-prior correlation | reported vs -.25..-.34 / -.16..-.29 | -.27 to -.35 | reported; prior intact |
| paws error | .11-.14 | .1177 | **hit** |
| needle / noise | inside their floors | +.002 / +.001 | **hit** |
| JevBench | .44-.49 | .4881 | **hit** |
| RSS JevBench path | <= 360 MB | 301.1 MB | **hit** |
| refuting pattern (ood > .13) | — | .1056, not met | not triggered |

Twelve hits, four misses (the promotion, the expected ood branch, random64 by one item, injection on both halves).
The bands were well placed this time (every band hit, three at an edge); the two calls that mattered went the other
way from the expectation: the ood branch came in as (i), the hoped-for outcome, and promotion_2se passed where it was
not expected and should not be read as a pass (G5-2). The amendment named no expected partition; (d) by condaqa was
the outcome G4-6 made likely.

## 5. Contamination, leakage, procedure

- The block's 4,000 lines are Gen 4's lines with new targets (ids, order, text identical; Opus P5-8); the scan of the
  100k file applies; no reserved proxy source is in the file (`by_block` shows r9's nine blocks plus `intent_soft`).
- Selection integrity: 4-family half A on both sides; half B unused and unopened (its all-family kernel reading is
  quoted, as in Gen 4); JevBench did not select; the argmax clause stayed report-only; the teachers saw only block /
  fold / fold2 lines (P4-11, unchanged).
- Nothing here changes the verdict.

## 6. Recommendation for Generation 6

Budget: about 17.9 h of the 25 h cap used (the engineer's 5 h reserve is outside it), about 7 h left until the refresh on
Sat 2026-11-07 05:30 IST; a four-seed generation on two 2xT4 kernels costs 2.1 h. The candidates, weighed:

| option | GPU-h | what it would identify | verdict |
|---|---|---|---|
| confirmation re-run of intentC, seeds 4-7 | 2.1 | an 8-seed promotion reading; an 8-seed branch (i) | no: condaqa already has eight runs at +.03 and blocks (a) whatever the seeds say; the selection pass is a half-A artefact (G5-2), and branch (i) is already robust (G5-3) |
| condaqa-targeted fix (abstain items, reweighting, a dont_know block) | 2.1 + a Kaggle CPU build + scan | a fix for a cost whose driver (content vs schedule) is not named | not this week: two changes against the incumbent, no pre-registered mechanism; design after G5-7's question is answered |
| r9 soft relabel (arm C rule on r9's 29,980 teacher items) | about 60 teacher-h + 2.1 | the lever branch (i) points to; dose-free | not this week and not before gate v3; plan it across three or more weeks of cap |
| gate v3 design | 0 (CPU) | the pre-registered pass table the relabel needs (templates, buckets incl. 21+, sharpness at tau_soft, held-out folds, position checks) | **start now**, its own document, in parallel with Gen 6 |
| schedule control: r9 + 4,000 re-sampled r9 lines | 2.1 (a trivial line-sampling build, no new text, no scan) | content vs schedule for the label-insensitive group (G5-7); re-reads the condaqa floor itself | the next 2.1 h after Gen 6 (this week only if the engineer wants to use the remaining 4.9 h; otherwise Gen 7) |
| r9 + musique32 (Fable Gen 3 §6, the pre-registered follow-on) | 2.1 | names the condaqa driver against the new +.03 reference; restores the only block that paid for itself (multi-hop +.42, extraction +.20) | **yes: Generation 6** |

**Recommendation: Generation 6 = r9 + musique32**, as pre-registered in the Fable Gen 3 audit §6 and carried as the
conditional follow-on in the Gen 5 amendment (`fable_gen4_audit.follow_on`; the "about 7 h left" condition is met).
`train_r12_mus60k` = r9's 57,388 lines + the 3,000 musique32 lines of the scanned 100k file, byte-identical and in order
(60,388 items, a strict line subset, no new scan); recipe g32-1-lr12e5, seeds 0-3, two 2xT4 kernels. The build is a
line extraction lighter than Gen 5's arm C rebuild (`environment_note`); anything heavier goes to a Kaggle CPU notebook.

Why this one and not the schedule control first: both cost 2.1 h and both read the condaqa floor against the new
reference, but musique32 also answers the roadmap question the Gen 3 audit left open (can the one block that moved a
selection-adjacent family come back without the Gen 3 condaqa cost) and gives a third dose point of a different kind
(3,000 long hard items, no K-rich items, +5 % steps). The schedule control is the cleaner experiment on G5-7's question
and should follow; if the engineer prefers to answer G5-7 first, swapping the order costs nothing.

Pre-register (before any GPU; commit at least 10 min before the push, with the margin Gen 4 had rather than Gen 5's;
dispatch record in its own file):
- **Promotion guard (G5-2), decided before the run**: the threshold is the larger of the pooled-SD and baseline-SD
  thresholds; the kernels' all-family both-halves reading must not be below the baseline's; a PASS is provisional
  until confirmed on four new seeds before `best.json` moves.
- Selection score: with musique32 trained, multi_hop_long leaves the score (B10) and the selection score is the
  3-family half-A score, baseline .6806 (seeds .7014 / .6632 / .6840 / .6736, SD .016): band .665-.700 (expected .68),
  no promotion expected; the 4-family score report-only.
- Multi-hop both halves >= .60 and extraction about .5 (Gen 2 / 3 read .68 / .51 with musique32 in a larger mix), report
  only; JevBench multi_hop (18 items) reported.
- calib-dev .790-.810 (expected .80); yes/no .635-.665; JevBench .45-.50; RSS <= 360 MB.
- **condaqa, the branch that decides, keyed on the Gen 4 / 5 reference (+.030 for a 4k addition)**: (i) delta <= +.035:
  musique32 costs what any addition costs, the driver of Gen 3's +.089 was not musique32 alone (the HelpSteer2 / PAWS
  hard blocks or the 12.6k dose), and the condaqa floor itself needs a dose-aware design before further additions;
  (ii) delta >= +.060: musique32 is the driver and must be re-labelled or rendered with an abstain option before it
  returns; (iii) between: inconclusive at four seeds, the schedule control is the next run. Report per-seed dont_know
  share, mean p(dont_know), the length-prior correlation (baseline -.25 to -.34, Gens 4 / 5 -.16 to -.35) and pick share
  by length quintile, as G4-6 / G5-1.
- ood .095-.115 at the baseline (no intent block; block-source share about .206, mean max-prob about .308); the
  g32_ood_reading script run on the outputs. wide_k .09-.11 (no K-rich items: a reading under .08 would favour the
  schedule over the items, G5-4); PAWS .12-.14 (the same test: PAWS <= .118 with no K-rich items and +5 % steps favours
  the schedule); injection as the baseline with no stability claim and no seed named (G5-5), argmax readings per seed;
  needle and noise inside their floors.
- Partition, first match: (a) promotion with every criterion (not expected); (c) condaqa delta >= .060 (branch ii);
  (d) a floor fails without (c): per-suite reading with the condaqa branches; (b) every floor passes: "r9 + musique32 is
  Gate-1-clean" and, only with condaqa (i), "additions cost condaqa +.03 regardless of block"; (e) anything else.

In parallel, on CPU: **gate v3**, as the pre-registered pass table for the r9 relabel that branch (i) now licenses
planning. It should cover, per r9 template family and per K bucket including 21+: held-out-fold accuracy against gold,
position-shift invariance, TV between the two teachers, sharpness at the fitted tau_soft (no target above .99),
agreement with r9's existing 17M-teacher targets where both exist (the relabel replaces them), and the dose-free argument
of G5-7 stated as a prediction (the relabel should not move condaqa, wide_k or PAWS at all; if it does, the label-
insensitive group was never about items or schedule). Budget it at about 60 teacher GPU-h over three or more weeks
inside the 25 h cap with the 5 h reserve untouched, and do not spend any of it before the gate is committed.
