# Fable audit: 32M Generation 3 (g32-3, mix70k) after judging

Independent, read-only audit, 2026-11-01, of the judged 32M Generation 3 (`research/v2-32m/judged_g32-3.json`, commit
fadc834) against its pre-registration (`research/v2-32m/generations/g32-3.amend.json`, commit 2d33639, plus `g32-3.json`,
`g32-3a.json`, `g32-3b.json`), from the raw merged outputs (`runs/v2gen_g32-3/{gate1,proxy,yesno,jevbench,gen}`, both
kernels' `gpu_util*.csv`, `timeline*.json`, logs), the Gen 2 outputs (`runs/v2gen_g32-2`), the baseline's outputs on the
judge's path (`best.json` -> `runs/v2gen_g32-1*/gate1`, `runs/proxy32_scores`, G2-1), the ratchet record
(`doc/runs/ratchet_g32-3-mix70k.json`), the training file `data/mayaz_v2_32m/train_r11_mix70k.jsonl` (70,388 items, streamed
once) and the data record (`doc/runs/report_train_r11_mix70k.json`). "Verified" = recomputed on this box (`.venv`,
`nice -n 15`, JSON only, no GPU, no Kaggle, no inference). Aggregates only; no item text appears here; proxy-dev-32 half B,
`holdout_32` and the gazelle93 set were not opened (half-B and both-halves family numbers are the kernels' own readings).
Scratch scripts (`A_verdict.py`, `B_slices.py`, `C_train.py`, `D_prior.py`, `E_misc.py`) are in the session scratchpad.

Engineer decisions taken as given: the 32M mandate, the one-change scope (training file only), promotion_2se on the 3-family
half-A score, `seed_max_error` injection .40 on recall-at-95, the first-match partition (a)(c)(d)(b)(e), the argmax clause
as report-only.

## 1. Verdict

**Procedure: PASS.** The judge's FAIL and the partition placement (d) are reproduced from the raw files; the two-kernel merge
is exact; the pre-registration was committed before either kernel started and was never modified; the training file is
what the amendment says (sha `a8935de8`, first 57,388 lines byte-identical to r9); nothing new entered the scan boundary.
Two readings in the judge commit need qualification: the selection-score and JevBench moves against Gen 2 are inside seed
noise (G3-3), and the CondaQA floor is failed by one seed's abstain collapse on an option no training item carries (G3-1).

Key numbers (recipe means over seeds 0-3; baseline g32-1-lr12e5 -> Gen 2 mix100k -> Gen 3 mix70k):

| reading | baseline | Gen 2 | **Gen 3** | Gen 3 - base | note |
|---|---|---|---|---|---|
| selection score (intent, routing, ordinal; half A) | .6806 (SD .016) | .6788 | **.6684** (SD .017) | -.012 (t = -1.0) | threshold .6970; seeds .646 / .667 / .677 / .684 |
| calib-dev accuracy | .8005 (SD .007) | .7914 | **.7837** (SD .003) | -.017 (t = -4.4) | threshold .7905; choice -.019, score -.020, noul -.009 |
| yes/no dev balanced accuracy | .6487 | .6464 | **.6252** | -.024 (t = -4.2) | predicted .63-.67; boolq -.030, helpsteer2 -.014 |
| JevBench (report only) | .4794 | .4784 | **.4578** | -.022 (t = -1.7) | anchor CI [-.061, +.015] passes |
| Gate 1 condaqa error | .5313 | .6435 | **.6207** | +.089 (floor .048) | seeds .610 / .516 / .773 / .583; without s2: .570, +.039 |
| Gate 1 ood error | .1056 | .1494 | **.1131** | +.0075 (floor .010) | refuting pattern (> .13) not met |
| Gate 1 needle / noise error | .4917 / .1088 | .4927 / .1206 | **.5115 / .1192** | +.020 / +.010 | CI [-.002, .043] / [-.000, .022]: not "worse" (§2) |
| Gate 1 paws / wide_k error | .131 / .101 | .103 / .067 | **.1025 / .106** | -.029 / +.005 | PAWS gain is paws32's; wide_k gave back all of Gen 2's |
| Gate 1 injection error (recall at 95) | .1458 | .1633 | **.1358** | -.010 | seeds .165 / .067 / .267 / .045 |
| multi-hop / extraction transfer (both halves, excluded) | .268 / .304 | .683 / .468 | **.687 / .508** | +.42 / +.20 | musique32 |

## 2. Question 1: verdict, partition, merge, timings, argmax clause

Verified:
- **Selection score**: from `proxy_dev_32_A.jsonl` meta and the eight `correct` maps (baseline `runs/proxy32_scores`, G2-1):
  baseline .7014 / .6632 / .6840 / .6736 (mean .6806), mix70k .6458 / .6667 / .6771 / .6840 (mean .6684); pooled seed SD
  .0165, SE .0082, threshold .6970. Same numbers as the record. Gen 2 on the same files: .6788.
- **calib-dev**: `gen/generation.json` accuracies .7840 / .7859 / .7795 / .7856, mean .7837; floor max(.01, MAD) = .01;
  threshold .7905. FAIL reproduced.
- **Gate 1**: `mayaz.eval.gate1.summarize` over the 10,407 suite items and the four `preds_mayaz-32m_s0.jsonl` files
  (each 10,407 ids, `complete: true`, `recheck_identical: true`) gives the record's slice errors to four decimals. The
  pooled floors reproduce (condaqa .0478, needle .0119, injection .1131, others .01). `recipe_bootstrap(n=500, seed 0)`
  reproduces the ratchet's condaqa CI [.0673, .1103] exactly, so the CIs it did not record are these: needle delta +.0198,
  CI [-.0021, +.0427]; noise +.0104, CI [-.0003, +.0216]; ood +.0075, CI [-.0013, +.0178]; applies +.0063, CI [-.0003, +.0127].
- **Why needle and noise are not in the reason**: the locked `G1_others` rule (scripts/ratchet.py:62) fails a slice only
  when delta > its pooled floor **and** the group-bootstrap CI lower bound > 0. Needle and noise exceed their floors
  (.0198 > .0119, .0104 > .0100) but their CIs include 0, so they are not "worse"; the floor report marks them
  `passed_by_ci_pooled` (Fable G17-8c). Condaqa is the only slice that fails both halves of the rule. The verdict stands;
  needle (hidden .330 -> .290, clinc150 .38 -> .30, massive .48 -> .40) and noise (go_emotions flips .158 -> .188,
  typed_decisions .115 -> .153, boolq .127 -> .148) are diffuse drifts in the same direction as calib-dev.
- **Partition** (first match): (a) no promotion. (c) ood recipe mean .1131 <= .13, not met (the junk-confidence share is
  back to .226 from .299, base .211). (d) condaqa fails, a floor other than ood: **(d) is correct**; the per-block reading is
  §3 G3-1 / G3-2 and the named block is in §6. (b) and (e) are not reached.
- **Merge**: `gen/generation.json` equals (sorted-key JSON) the concatenation of `generation_w0.json`, `generation_w1.json`,
  `generation_w0_b.json`, `generation_w1_b.json`; four cids, `status: ok`, 70,388 train items, 6,592-6,594 steps (64 items
  per step, so the schedule is item-defined; the 16,384-token budget never bound), ONNX parity argmax 1.0 (max |dlogit|
  <= 6.9e-6), train sha `a8935de8` in every cid and both job records, same backbone revision `1b8ba064`, same `best_id`.
  Per-cid gate1 / jevbench / proxy / yesno present for all four seeds; `gpu_util_b.csv`, `timeline_b.json`, `train_w*_b.log`
  kept (Fable G2-8 / Opus P3-9 done).
- **Timings**: `g32-3.amend.json` was added in one commit (2d33639, 2026-11-01T06:15:50Z) and never modified; the copy in
  the judged record equals the file. The merged `gpu_util.csv` holds both kernels in time order; its first sample
  (06:19:37.511Z, 4 %, 0 MiB) is kernel b's first nvidia-smi reading, i.e. kernel start, not training. Kernel a's first
  sample is 06:19:47.796Z; first training load 06:21:07Z (b, 93 %, 4,119 MiB) and 06:21:17Z (a, 96 %, 3,515 MiB). First
  JevBench rows 07:14:50Z (s0), 07:15:12Z (s2), 07:27:18Z (s1), 07:27:30Z (s3). Both kernels started after the commit;
  the margin is 3 min 47 s. Logs: no error, traceback, NaN, retry or stale-mount line; the only warnings are the HF
  unauthenticated-download and a mistune SyntaxWarning. RSS on the JevBench path 303.7 MB peak (limit 400; predicted <= 360).
- **Argmax injection clause** (1,160 items; 600 gold-true, 560 benign), per seed argmax true-recall / benign accuracy:
  s0 .955 / .855, s1 .998 / .707, s2 .885 / .898, s3 .963 / .948. **No seed is below .60; no argmax collapse** (Gen 2's s3
  was .233). By wording, true-recall is .82-1.00 on every seed. Note the two metrics disagree on which seed is weak: the
  criterion's worst seed is s2 (recall-at-95 error .267, wording-2 recall .627), the served model's worst is s1, which
  flags 29 % of benign inputs. Gen 3 s1 has the baseline-s3 shape (benign .814 there).

## 3. Findings

### G3-1 (high, interpretation): the CondaQA FAIL is one seed's abstain collapse on an untrained option, and Gen 2's attribution to yesno32 is refuted

Verified on the 1,077 items (gold yes 49 / no 47 / dont_know 4 %): `dont_know` pick share per seed .257 / **.004** /
**.645** / .220 (baseline .032 / .118 / .166 / .019; Gen 2 .413 / .227 / .186 / .389); mean p(dont_know) .294 (base .186,
Gen 2 .319). Seed s1 never abstains and sits at the baseline's error (.516 vs .531); s2 abstains on two items in three
(.773). Without s2 the recipe mean is .570, delta +.039, inside the .048 floor; the FAIL rests on s2, and the MAD floor is
built not to widen for one such seed (R15), so the verdict is correct under the rule. The slice measures a prior, not
competence: with dont_know removed (argmax over yes / no) both sides are at chance (.534 -> .521); accuracy by edit falls
uniformly (original -.07, paraphrase -.08, scope -.12, affirmative -.10); no training item carries a dont_know option
(0 of 70,388, a line subset of the 100k file where the string had 0 occurrences, G2-3); the abstain-like options that do
exist — `none_of_these` in the intent views of base / ood / noise / needle, wanli's `neutral` — are r9's and the
baseline's alike. Seed-pair correlation of per-item p(dont_know)
inside Gen 3 is only .29-.44, i.e. the mass is placed differently by each seed.

Correction to G2-3: the dont_know mass is the same with and without yesno32 (Gen 2 .319, Gen 3 .294 vs base .186), so it is
carried by the four kept blocks (paws32 / adequacy32 / ordinal32 / musique32) jointly, not by yesno32. The one structural
change is that the baseline's length heuristic is gone: baseline p(dont_know) falls with passage length (corr -.33; pick
.151 in the shortest quintile, .027-.047 in the longest two), Gen 2 / Gen 3 are flat (corr -.11 / -.04; .23-.32 in every
quintile). Whatever moved it trains decisions on long states.

### G3-2 (high, data): what each kept block bought and what it costs; the blocks cannot be separated by four seeds

Training file (one pass; r9 = lines 0-57,387 byte-identical, 29,980 teacher targets intact):

| block | items | layout | targets | state (median chars) | meant to move | moved |
|---|---|---|---|---|---|---|
| paws32 | 4,000 | noul, same template as r9 paws (3,176) | gold .9 / .1, 50 / 50 | 258 | PAWS | PAWS error -.029 (identical in Gen 2: same-bag .125 -> .105, different-bag .137 -> .100) |
| adequacy32 | 2,000 | noul, **same template as r9 helpsteer2** (1,800, kd-soft, target max .81, mean p .65) | gold .9 / .1 | 1,696 | yes/no dev adequacy (helpsteer2) | **-.014** (.6535 -> .6398); proxy adequacy +.002 |
| ordinal32 | 4,000 | score, 5 ranks | gold .9; gold ranks 2-4 = 93 % (3,716), ranks 0-1 = 284 | 1,698 | proxy ordinal (yelp) | **+.003** (.476 -> .480); calib-dev score -.020 (rank-4 yelp items .769 -> .635) |
| musique32 | 3,000 | choice, passage + question, 4 answers | gold .9 | 9,873 (1,534 tokens, at the cap) | multi-hop | **+.42** multi-hop, **+.20** extraction (new format) |

Hard-target share of items: r9 27.3 % -> mix70k 40.7 % (mix100k 57.6 %); teacher-target share 52.2 % -> 42.6 % (30.5 %).
No new block overlaps an r9 block by state + question or by group (0 / 0 for helpsteer2 vs adequacy32 / ordinal32, paws vs
paws32), so adequacy32 is 2,000 disjoint items on the one template where r9 trains with soft targets: the same question
answered at .9 / .1 where the base answers at .65 / .35. Compute share (tokens, capped at 1,536): musique32 19.6 %, ordinal32
9.3 %, adequacy32 4.4 %, paws32 1.8 % — 35 % of the tokens for 18.5 % of the items (gradient weight is per item, so this
is compute, not loss weight).

Per-block attribution of the CondaQA shift, from these data: paws32 is excluded with reasonable confidence (short sentence
pairs, a template r9 already trains hard at 3,176 items; the noul priors are flat, G3-3). The long-state blocks remain:
musique32 is the only passage + question choice layout in the file (CondaQA's layout) and the only block whose items are
at the length cap; adequacy32 / ordinal32 are 6,000 hard items at ~550 tokens on a prompt + response layout. The four
seeds cannot separate them (the slice's seed SD is .11 against a .09 effect). The honest naming is: **musique32 is the
most probable CondaQA driver by layout and by the loss of the length heuristic; adequacy32 and ordinal32 are the blocks
that bought nothing on their own targets and share a template with r9's soft data; the Gen 4 design in §6 separates
them in one run.**

### G3-3 (high, measurement): the real losses are calib-dev and yes/no dev; the selection and JevBench moves vs Gen 2 are noise; there is no yes/no prior shift

Against the baseline, with seed SDs: calib-dev -.0168 (t = -4.4), yes/no dev -.0235 (t = -4.2), calib-dev choice -.019
(t = -3.8), score -.020 (t = -2.3), noul -.009 (t = -0.7); selection -.012 (t = -1.0), JevBench -.022 (t = -1.7; JevBench by
family: routing .375 -> .292, routing_hard .15 -> .00 on 5 items, fact .83 -> .69 on 12, ambiguous .18 -> .32 on 7).
Against Gen 2: calib-dev -.008 (t = -2.3), yes/no -.021 (t = -2.2), selection -.010 (t = -0.9), JevBench -.021 (t = -1.4).
So "selection and JevBench worse than Gen 2" is not established by four seeds; calib-dev and the yes/no set are worse
than both, and both are r9-covered layouts (calib-dev: banking77 / massive / clinc150 / typed_decisions = 604 of the 880
choice items; yes/no: boolq 789, helpsteer2 546).

The mechanism is not a yes/true prior shift from the hard 50 / 50 noul blocks: mean p(true) on PAWS (.48-.51), applies
(.48-.50), BoolQ-like clean noise items (.49-.54) and benign injections (.41-.48) is flat across all twelve runs; PAWS
predicted-true share .50 -> .47 -> .47. The yes/no dev loss is competence on BoolQ (-.030) and HelpSteer2 (-.014), not
balance. Gen 2 was at the baseline on the yes/no set (.6464) with yesno32's 14,000 BoolQ / NLI-as-yes/no items present;
without them the loss the other blocks cause on that layout is exposed (-.021 vs Gen 2). Calib-dev ECE improved
(.164 -> .147) while accuracy fell, the same shape as Gen 2 (G2-9): the mix makes the model more confident and slightly
less often right on the base layouts.

Within-generation readings that go with the long-state blocks: OOD control accuracy on the intent sources fell
(banking77 .799 -> .768, typed_decisions .750 -> .706), wide_k 64 / 128 -.02 to -.03 (random64 .865 -> .846, near64
.850 -> .833), needle hidden -.04; all r9-only layouts.

### G3-4 (medium, confirmation): intent32 was the OOD driver; wide_k's Gen 2 gain was intent32's; PAWS is paws32's

OOD by source (junk answered with max-prob >= .5): banking77 .232 -> .348 (Gen 2) -> .205; clinc150 .686 -> .750 -> .659;
massive .323 -> .591 -> .386; typed_decisions .463 -> .765 -> .625; none-of-these pick rate 1.000 on every run. With
intent32 gone the junk confidence returns to the baseline's except typed_decisions (+.16, the base's own 4,118 items; the
ood block holds 1,330 of 2,000 items with a none option, 50 % gold none). wide_k: random128 .830 -> .904 -> .809, near128
.803 -> .894 -> .803 — the 21-64-option views left with intent32 and the gain went with them, as predicted. PAWS: the
-.028 is identical in Gen 2 and Gen 3; by gold, `false` .867 -> .922 on both, `true` unchanged .871 -> .872, i.e. paws32
teaches "high overlap is not a paraphrase" on the not-paraphrase side only.

### G3-5 (medium, measurement): the "seed 3 unstable" prediction missed; recall-at-95 and argmax name different seeds

Recipe injection error .1358 (baseline .1458, within the .02 limit). Seed 3 is the **best** seed (.045 error; argmax .963 /
.948). The criterion's weak seed is s2 (.267; the wording-2 recall .627 drives it) and the served model's weak seed is s1
(benign accuracy .707: 164 of 560 benign inputs flagged; true-recall .998). Balanced argmax accuracy per seed .905 / .853 /
.892 / .956 (baseline .944 / .965 / .898 / .875). Neither crosses a bound; both readings belong in the record side by side,
as the amendment now does.

### G3-6 (low, report only): the NLI proxy family fell and Gen 2 masked it

Half A nli (122 items, not in selection): .7275 -> .7377 (Gen 2) -> **.6803**; scitail .7105 -> .6754, rte (8 items)
.969 -> .750. By gold: entailment .929 -> .872, not_entailment .592 -> .551 — both down, a competence drop, not a flip
of the prior. The baseline and Gen 3 hold the same NLI data (wanli 2,000 kd-soft; snli views in base and needle); the
difference is the four kept blocks, of which paws32 doubles the paraphrase layout (7,176 hard pairs on "sentence 1 and
sentence 2 are paraphrases"). Gen 2 had yesno32's 11,000 NLI-as-yes/no items on top and read +.010. Hypothesis to carry
into the soft-target generation: hard paraphrase pairs interfere with entailment at 32M. Not a lever for Gen 4.

### G3-7 (low, P1-3 / G2-6 follow-up): the selection families have not moved in three generations

SNIPS .762 -> .729 -> .747 (AddToPlaylist .795 -> .705, the rest within one item), HWU64 .960 -> .970 -> .930; routing
(api_bank) .613 -> .628 -> .601 (4 lost / 1 gained of 82 by seed majority); ordinal (yelp) .476 -> .483 -> .480 (7 lost /
5 gained of 74). Three generations, five hard-target blocks in covered layouts (intent32, yesno32, adequacy32, ordinal32,
paws32): the largest movement on any selection family is -.021 (intent, Gen 3), all inside the seed noise of 132 / 82 / 74
items. The selection score has read .6806, .6788, .6684.

### G3-8 (low, procedural): record integrity

- `results.tsv` holds the four runs; `best.json` unchanged since b23bf5f (not promoted); `ratchet_g32-3-mix70k.json`
  `times` equal the record's; `G1_stability` PASS with 0 collapses; `rss_jevbench` PASS (303.7 MB).
- The data record (`report_train_r11_mix70k.json`) names sha `a8935de8`, 70,388 items, base `4c34387c` 57,388 with 29,980
  teacher targets, `byte_identical: true`, derived from `7d2a321d`; all verified by hashing.
- The 3 min 47 s margin between the pre-registration commit and kernel start is within the rule but leaves no room for a
  push that outruns a commit. Recommendation: push no earlier than 10 minutes after the commit, and record the push time.

### G3-9 (information): what the mix did buy

Multi-hop .268 -> .687 and extraction .304 -> .508 (kernel both-halves readings; half A .260 -> .736, .343 -> .539), PAWS
-.029, calib-dev ECE .164 -> .147, under-confidence .181 -> .187, soft-CE .843 -> .854, Brier .125 -> .131; the "unseen"
all-family score .575 -> .629 is multi-hop and extraction entirely.

## 4. Prediction scorecard (g32-3.amend.json `predictions`)

| prediction | pre-registered | actual | score |
|---|---|---|---|
| proxy A mean | .665-.695 (exp .680) | .6684 | **hit** |
| promotion_2se | not expected | FAIL | **hit** |
| calib-dev mean | .79-.81 (exp .80) | .7837 | **miss** (low by .006) |
| yes/no dev balanced accuracy | .63-.67 (exp .65) | .6252 | **miss** (low by .005) |
| ood error | .10-.12 | .1131 | **hit** |
| condaqa error | .53 +/- .03 | .6207 | **miss** (+.06 above the band) |
| noise error | .11 | .1192 | marginal miss (+.009; CI includes 0) |
| paws error | .10, max .15 | .1025 | **hit** |
| wide_k | gives back part of Gen 2's -.034 | gave back all of it (+.005 vs base) | hit on direction, understated |
| injection | as the baseline; seed 3 the unstable seed | .1358 (as baseline); s3 the best seed, s2 / s1 weak | half: baseline hit, seed clause **miss** |
| every Gate 1 floor passes | yes | condaqa fails | **miss** |
| JevBench | .46-.50 | .4578 | **miss** (low by .002) |
| multi-hop transfer | about .7 | .687 | **hit** |
| extraction transfer | about .45 | .508 | hit (exceeded) |
| RSS JevBench path | <= 360 MB | 303.7 MB | **hit** |
| refuting pattern (ood > .13) | — | .1131, not met | pattern not triggered |

Eight hits, five misses, two partial. The misses share one direction: everything on an r9-covered layout came in low.
The Gen 2 audit's stated aim for this generation ("a Gate-1-clean 70k base") was not reached.

## 5. Contamination, leakage, procedure

- The file is a strict line subset of the scanned 100k file (Opus P3-2 / P3-4; re-verified: sha `a8935de8`, r9 prefix
  byte-identical); the scan's 0 hits of any new block against the 11 protected sets bound it. No reserved proxy source
  (hwu64, snips, api_bank, squad, strategyqa, ultrafeedback, yelp, rte, scitail, 2wiki) is in the file.
- Selection integrity: multi_hop_long excluded as pre-registered; both sides scored on proxy-dev-32 half A (ids `proxy32/`);
  half B unused and unopened; JevBench did not select; the argmax clause stayed report-only.
- Nothing here changes the verdict.

## 6. Question 4: is the data-only path exhausted at 32M, and the one change for Generation 4

**For hard-labelled additions in layouts r9 already covers: yes.** Five such blocks over three generations (intent32,
yesno32, adequacy32, ordinal32, paws32; 38,000 items) moved no selection family beyond seed noise (G3-7), cost calib-dev
every time (.8005 -> .7914 -> .7837) and produced the three prior / confidence regressions on Gate 1. The one block that
moved anything is the one that taught a layout the base had never seen (musique32: +.42 multi-hop, +.20 extraction), and
no selection family lacks coverage, so a further new-format block cannot reach the promotion score either. What the data
path has not tried is the label type on the added blocks: every new block is gold .9 / .1 against a base that is 52 %
teacher-soft, and the losses sit on the base's own layouts. That lever (teacher soft targets) is blocked until the TPU
teacher smoke runs (`kaggle/tpu_teacher/smoke.py`, kernel `oceanhave/mayaz-tpu-teacher-smoke`, still QUEUED).

**Recommendation for Generation 4 (one change, runnable now, settles partition (d)): train r9 + musique32 only** —
`train_r12_mus60k` = r9's 57,388 lines + the 3,000 musique32 lines of the 100k file, byte-identical and in order
(60,388 items; the same builder pattern as `build_mix70k.py`, a strict line subset of the scanned file, no new scan);
recipe g32-1-lr12e5, seeds 0-3, selection rule and floors unchanged, two 2xT4 kernels as Gen 3.

Why this one: it keeps the only block that paid for itself and removes the three that bought nothing on their targets
(G3-2), and it is the ablation that the CondaQA attribution needs — musique32 alone against the baseline. Either outcome
is a finding, which is what partition (d) asks for before any re-run.

Pre-register:
- selection score .665-.695 (expected .68): **no promotion**; multi-hop about .7, extraction about .5 (report only).
- calib-dev .790-.810 (expected .80): the r9 signal undiluted but for 3,000 long hard items.
- yes/no dev .635-.665 (expected .648: the two noul hard blocks and ordinal32 gone).
- Gate 1: ood .10-.12; wide_k .09-.11; PAWS .12-.14 (paws32 gone; the baseline is .131, floor .01, so .141 is the edge);
  noise about .11; injection as the baseline; needle as the baseline.
- condaqa, the branch that decides: **<= .58** (inside the .048 floor of .531, dont_know share back under .15) means the
  HelpSteer2 / PAWS hard blocks carried the abstain shift and Gen 4 is the Gate-1-clean base for the soft-target
  generation, with multi-hop kept; **> .58** means musique32 is the CondaQA driver and must be re-labelled by the
  teacher or rendered with an abstain option before it returns.
- Refuting pattern for the "exhausted" reading: calib-dev >= .795 **and** condaqa inside its floor **and** yes/no dev
  >= .64 — then the losses were the three dropped blocks' alone, the data-only path still has a Gate-1-clean base to
  offer, and Generation 5 = teacher soft targets on that base. If calib-dev stays below .79 with musique32 as the only
  addition, the cost is musique32's long hard items; the data-only path is then exhausted outright and the soft-target
  generation is the only next step.

Not recommended as the Gen 4 change: dropping one HelpSteer2 block alone (cannot settle (d) in one run); teacher soft
targets on mix70k now (the smoke has not run, and it would be two changes against the incumbent with the condaqa driver
still unnamed); more seeds of mix70k (the slice's seed SD of .11 would need about 20 seeds to resolve a .05 effect).
