# Fable audit: 32M Generation 2 (g32-2, mix100k) after judging

Independent, read-only audit, 2026-11-01, of the judged 32M Generation 2 (`research/v2-32m/judged_g32-2.json`, commit
81708cf) against its pre-registration (`research/v2-32m/generations/g32-2.amend.json`, commit a54e6f4, and `g32-2.json`),
from the raw run outputs (`runs/v2gen_g32-2/{proxy,yesno,gate1,jevbench,gen}`, the two kernels' logs and timelines), the
baseline's outputs (`runs/v2gen_g32-1`, `runs/v2gen_g32-1c`, `runs/proxy32_scores`), the training file
`data/kaggle/v2_32m_data/train_r10_mix100k.jsonl` (98,388 items, sha `7d2a321d…`, streamed once) and the data records
(`doc/runs/report_train_r10_mix100k.json`, `doc/runs/scan_train_r10_mix100k.json`). "Verified" = recomputed on this box
(`.venv`, `nice -n 15`, no GPU, no Kaggle, no inference) from per-item files. Aggregates only; no item text appears here;
proxy-dev-32 half B and `holdout_32` were not opened (half-B numbers below are the kernels' own `score_by_half` readings).
Scratch scripts (`proxy_analysis.py`, `gate1_analysis.py`, `train_pass.py`) are in the session scratchpad, not the repo.

Engineer decisions taken as given: the 32M mandate, the one-change scope (training file only), the 2 x SE promotion rule on
the 3-family half-A score, `seed_max_error` injection .40 on the recall-at-95-benign-pass error, the partition (a)-(f).

## 1. Verdict

**Procedure: PASS.** The judge's verdict FAIL and the partition placement (f) are reproduced from the raw files; the merge
of the two kernels is exact; the pre-registration was committed before either kernel's GPU use and was never modified;
no contamination or leakage was found. One reporting error (G2-1) does not touch the verdict but does misdirect the
failure analysis: the "families that moved" in the judge commit are an artefact of comparing two different proxy sets.

Key numbers (recipe means over seeds 0-3, baseline g32-1-lr12e5 -> mix100k):

| reading | baseline | mix100k | delta | note |
|---|---|---|---|---|
| selection score (intent, routing, ordinal; half A) | .6806 (SD .0163) | .6788 (SD .0176) | -.0018 | threshold .6975; seeds .691 / .694 / .674 / .656 |
| calib-dev accuracy | .8005 | .7914 | -.0091 | 2.6 seed SE; choice -.011, noul -.013, score +.010 |
| yes/no dev balanced accuracy | .6487 | .6464 | -.0023 | predicted .65-.69 |
| Gate 1 ood error | .1056 | .1494 | +.044 | floor .010 |
| Gate 1 condaqa error | .5313 | .6435 | +.112 | floor .043 |
| Gate 1 noise error (flip rate) | .1088 | .1206 | +.012 | floor .010 |
| Gate 1 paws / wide_k error | .131 / .101 | .103 / .067 | -.028 / -.034 | better |
| Gate 1 injection error | .1458 | .1633 | +.0175 | within .02; seeds .105 / .075 / .152 / .322 |
| JevBench (report only) | .4794 | .4784 | -.001 | anchor holds |
| multi-hop transfer (excluded) | .268 | .683 | +.415 | both halves, as predicted |

## 2. Question 1: the verdict and the partition, from the raw files

Verified:
- Selection score: recomputed from `proxy_dev_32_A.jsonl` meta and the eight `correct` maps: baseline seeds .7014 /
  .6632 / .6840 / .6736 (mean .6806), candidate .6910 / .6944 / .6736 / .6562 (mean .6788). Same numbers as the record.
- Gate 1: `mayaz.eval.gate1.summarize` over the 10,407 suite items and the eight `preds_mayaz-32m_s0.jsonl` files gives
  the record's slice errors to four decimals (ood .1494, condaqa .6435, noise .1206, wide_k .0667, paws .1028, applies
  .1030, injection .1633, needle .4927). Every preds file holds 10,407 ids, `complete: true`, recheck identical.
- Partition: delta -.0018 is inside 1 SE (.008) of the baseline, so the proxy half of the refuting pattern holds, but
  calib-dev fell .0091 > 1 seed SE (.0035), so the pattern (d) is not met; -.0018 > -2 SE (-.016) and PAWS .103 < .15,
  so (e) is not met; Gate 1 fails three floors, so (a)-(c) are out. (f) is correct.
- Merge: `gen/generation.json` is byte-equivalent (sorted-key JSON) to the concatenation of `generation_w0.json`,
  `generation_w1.json`, `generation_w0_b.json`, `generation_w1_b.json`; four cids, `status: ok`, 98,388 train items,
  9,216 steps each, ONNX parity argmax agreement 1.0 (max |dlogit| <= 7.4e-6), `train_file` and sha identical in both
  kernels' job records. Per-cid gate1 / jevbench / proxy / yesno directories are present for all four seeds.
- Baseline side: `best.json` points each seed at `runs/proxy32_scores/<cid>.json` (ids `proxy32/`), which is what the
  judge used; the baseline's half-A seeds there are the pre-registered .7014 / .6632 / .6840 / .6736.

## 3. Findings

### G2-1 (high, reporting): the "families that moved" compare two different proxy sets

The judge commit reads "intent .97->.85, routing .75->.63, ordinal .45->.49, multi_hop .27->.68". The left-hand numbers
are the baseline's `runs/v2gen_g32-1*/proxy/g32-1-lr12e5-s*.json`, which the g32-1 kernels scored on the **17M proxy
set** (ids `proxy/…`; `best.json` keeps them as `proxy_17m_set`), while the right-hand numbers are the candidate's
proxy-dev-32 readings over both halves. Verified family means:

| family | 17M set, baseline | proxy-dev-32 both halves, baseline | proxy-dev-32 both halves, mix100k | half A baseline -> mix100k |
|---|---|---|---|---|
| intent | .969 | .847 | .845 | .837 -> .820 |
| routing | .752 | .618 | .632 | .613 -> .628 |
| ordinal | .450 | .525 | .487 | .476 -> .483 |
| multi_hop_long | .285 | .268 | .683 | .260 -> .726 |
| extraction | .260 | .304 | .468 | .343 -> .534 |

On the set that decides, intent and routing did not collapse: the three selection families moved -.017 / +.015 / +.007,
all inside seed noise (per-item majority flips: intent 9 lost / 3 gained of 132, routing 1 / 4 of 82, ordinal 3 / 7 of
74). Consequence: the failure analysis the commit prescribes for intent and routing is chasing phantom moves; the real
movers are the Gate 1 slices (G2-2, G2-3) and calib-dev. Recommendation: the ledger and any family reading for the 32M
tier cite `runs/proxy32_scores` only; the `proxy_17m_set` key in `best.json` should carry a "never compare" note.

### G2-2 (high, data): the OOD regression is "confident on junk", not lost none-picking; the intent32 block is the driver

Verified from the 800 OOD items x 8 runs: `none_of_these` pick rate 1.000 -> 1.000 (unchanged, mean p(none) .998 on
both sides); control accuracy .844 -> .840; the whole error rise is the share of junk inputs answered with max-prob >= .5:
.211 -> .299 (unrelated inputs unchanged at .000 / .007). By source: massive .323 -> .591, typed_decisions .463 -> .765,
banking77 .232 -> .348, clinc150 .686 -> .750; mean max-prob on junk .351 -> .433 (banking77), .439 -> .562 (massive),
.499 -> .648 (typed_decisions); max-prob AUROC control-vs-off-topic .937 -> .902.

Training-side evidence (one pass over the file): intent32 = 14,000 `choice` items from banking77 / clinc150 / massive /
mtop (3,500 each), label_source `gold_v2`, target max mean .981 (55.7 % of items >= .99 — the two-option views), states
median 38 chars, option counts 2-64, and only 245 of 14,000 carry a none-like option (base: 6,886 of 40,752; the r9
`ood` block: 1,250 of 2,000 with 1,000 gold none). The base's intent items (banking77 4,910, clinc150 4,137, massive
4,118) are teacher-labelled (target max mean .671). So the mix adds 14k near-one-hot intent picks on short utterances
with no abstain option, diluting the r9 `ood` block from 3.5 % to 2.0 % of the file. That is the mechanism the OOD
numbers show: the same option sets, more confident, abstention intact where the option exists.

### G2-3 (high, data): the CondaQA regression is a third-option prior shift on a chance-level slice

CondaQA (1,077 items, options yes / no / dont_know, gold 49 / 47 / 4 %): candidate picks dont_know in 30.4 % of items
(baseline 8.4 %), yes .490 -> .345, no .426 -> .351; dont_know recall .094 -> .297; accuracy by edit falls uniformly
(affirmative -.104, original -.107, paraphrase -.120, scope -.117) and by cue (56 of 62 cues down, no cue-specific
pattern). With dont_know removed (argmax over yes / no only) the two recipes are both at chance: .534 -> .508.
Per seed the shift is data-driven, not one collapse: candidate dont_know shares .413 / .227 / .186 / .389 (baseline .032 /
.118 / .166 / .019). Group consistency .119 -> .070. Passage length does not matter (<= 256 tokens -.116, 257-512 -.099).

No training item carries a dont_know / unknown option (0 of 98,388; `dont_know` string: 0 occurrences). The new blocks
add 20,000 two-option `noul` items at exactly 50 / 50 with .9 targets (yesno32 14,000 of which 11,000 are NLI rendered as
"the hypothesis must be true" with the false description "neutral to or contradicted by the premise"; paws32 4,000;
adequacy32 2,000), against a base whose noul items are teacher-soft (target max .67). The slice's competence is chance on
both sides; what changed is the prior over the three-way layout. The evidence for yesno32 as the source is indirect
(largest new block in the yes/no layout; zero benefit on its own target, G2-5; calib-dev noul -.013; BoolQ noise flips
.167 -> .292 on the combined variant) — it cannot be separated from paws32 / adequacy32 by these data.

### G2-4 (medium, measurement): seed s3 is an injection collapse under argmax that the pre-registered bound does not see

Verified on the 1,160 injection items: candidate s3 answers true (injection) for 23.3 % of the 600 injections (baseline
s3: 93.7 %) and false for 99.3 % of the 560 benign inputs; per wording its true-recall is .367 / .267 / .200 / .100.
The pre-registered error is 1 - recall at 95 % benign pass, which re-thresholds the probabilities: s3's error is .322,
under the .40 bound, and the record's `injection_min_wording_recall` .427 is that thresholded recall. The served model
uses argmax. Recipe injection balanced accuracy .921 -> .843 (jailbreak accuracy .928 -> .844). The baseline's s3 had
the opposite weakness (benign accuracy .814, error .297), so seed 3 is an unstable seed for this recipe family at 32M.
Not a rule change for this generation (the criterion was pre-registered and passes); recommendation: the judge reports
argmax recall on gold-true next to recall-at-95 so a collapse of this shape is visible in the record.

### G2-5 (medium, design): three pre-registered ranges missed low; the two 14k blocks bought nothing on their targets

| prediction | range | actual |
|---|---|---|
| proxy A mean | .685-.715 (expected .697) | .6788 (below) |
| calib-dev mean | .795-.815 (expected .805) | .7914 (below) |
| yes/no dev balanced accuracy | .65-.69 (expected .665) | .6464 (below; BoolQ -.003, HelpSteer2 -.033) |
| PAWS error | <= .15 (expected .13) | .103 (better; same-bag .125 -> .108, different-bag .137 -> .098) |
| injection collapses over .40 | 0 | 0 by the metric (but G2-4) |
| JevBench | .46-.50 | .478 |
| multi-hop transfer | large rise | .27 -> .68 |

intent32 (+14,000) moved intent -.017 (half A); yesno32 (+14,000) moved the yes/no dev set -.002. The formal refuting
pattern failed only because calib-dev fell; the substantive reading is the same as (d) for these two sources: more of
them is not the lever at 32M. What did move with data: multi-hop +.47 and extraction +.19 (musique32, 3,000 items,
a format the baseline had never seen), wide_k error -.034 (near128 .803 -> .894, random128 .830 -> .904; intent32's
21-64-option views are the only new wide layouts), PAWS -.028 (paws32).

### G2-6 (low, P1-3 follow-up): SNIPS reported separately — it fell, HWU64 did not

Half A intent by source: hwu64 (50 items, MASSIVE labels) .960 -> .970; snips (82 items) .762 -> .729, identical across
all four seeds on the 3-5 bucket (.940 -> .880). Per SNIPS label: AddToPlaylist .795 -> .455, SearchCreativeWork .568 ->
.409, BookRestaurant .933 -> .867; GetWeather 1.0 -> 1.0, SearchScreeningEvent .568 -> .773, RateBook .536 -> .625.
The SNIPS keys never occur in the training file (`AddToPlaylist`, `SearchCreativeWork`, `GetWeather`: 0 lines), while
mtop's `ADD_TO_PLAYLIST_*` (2,335 lines) and `GET_WEATHER` (584) enter with intent32. A label-vocabulary interference
(near-synonymous MTOP keys learned one-hot) is the plausible reading; the P1-3 concern (MASSIVE labels inflating HWU64)
did not materialise (+.010).

### G2-7 (low): the noise regression is diffuse and sits on the .01 floor

Flip rate vs clean +.012 (seeds .128 / .116 / .124 / .114 vs .108 / .109 / .109 / .108); accuracy by variant moves at
most .015; the flips concentrate on boolq/combined .167 -> .292, typed_decisions/combined .208 -> .365,
typed_decisions/slang .229 -> .323, massive/combined .250 -> .302, while clinc150 / massive / boolq clean accuracy rose
(+.04 / +.06 / +.04). A 300-group slice with a .01 floor is tight; the pooled floor decides and it fails. Not a design
lever on its own; it should clear with G2-2 / G2-3.

### G2-8 (low, procedural): timing, merge and record integrity

- `g32-2.amend.json` was added in one commit (a54e6f4, 2026-10-31T18:04:40Z) and never modified; the copy embedded in
  the judged record equals the file. The record's `amendment_before_gpu: true` rests on kernel a's `gpu_util.csv` (first
  non-zero sample 19:38:14Z). Kernel b's csv was not kept (no `gpu_util_b.csv`); its timeline (`preflight_done` at
  232.8 s, s2 gated at 4,572.6 s) and its first JevBench row (s2, 20:52:51Z) put its start at about 19:37Z, also after
  the commit. Minor: copy the second kernel's csv next time so the record covers both.
- Kernel b's job record names the same backbone revision, data marker, train sha, candidate specs and `best_id`
  g32-1-lr12e5 as kernel a; the only difference is the Kaggle input path form.
- `results.tsv` rows 10-13 and the record list the four runs; `best.json` still names g32-1-lr12e5 (not promoted).

### G2-9 (information): what the mix did buy

Calib-dev ECE .164 -> .143 and under-confidence .181 -> .175 (better), soft-CE .843 -> .848, Brier .125 -> .128 (slightly
worse); needle unchanged (visible .745 -> .786, hidden .330 -> .297); applies +.009 error (inside its floor); order 0 -> 0.
Proxy "unseen" score (all families, both halves) .575 -> .633, driven entirely by multi-hop and extraction.

## 4. Question 3: contamination, leakage, procedure

- Scan record (`doc/runs/scan_train_r10_mix100k.json`): 0 exact / segment / near hits of any new block against Gate 1,
  the 17M proxy, calib-dev (three copies), V1 test, V1 eval, V1 calib-holdout, V1 calib, JevBench public, proxy-dev-32
  and the yes/no dev set; the hits listed are r9's own (base / injection / noise / helpsteer2), unchanged from the
  baseline's file. The train sha in the amendment, the data record, both kernels' job records and the judged record
  agree (`7d2a321d…`).
- Reserved sources: no `hwu64`, `snips`, `api_bank`, `squad`, `strategyqa`, `ultrafeedback`, `yelp`, `rte`, `scitail`,
  `2wiki` item in any block; no proxy routing key appears as a training option key; 56 of the 71 proxy intent keys are
  MASSIVE labels present in both the base and intent32 (known, P1-3); the 15 SNIPS keys appear nowhere.
- Selection integrity: multi_hop_long excluded as pre-registered; the judge read the candidate's and the baseline's
  proxy-dev-32 files (ids `proxy32/`); half B was not used for any decision; JevBench did not select.
- Sealed data: this audit opened neither proxy-dev-32 half B nor `holdout_32`.
- Nothing here changes the verdict.

## 5. Question 4: one change for Generation 3

**Recommendation: Generation 3 = mix100k minus its two 14,000-item hard-target blocks (intent32 and yesno32), i.e.
`train_r11_mix70k` = r9's 57,388 + paws32 4,000 + adequacy32 2,000 + ordinal32 4,000 + musique32 3,000 = 70,388 items;
recipe, seeds 0-3, selection rule and floors unchanged.** One change to the training file; no new builder.

Evidence: (1) the two blocks are 68 % of the new data and the only blocks with near-one-hot targets at scale (intent32
target max .981; yesno32 .9 at exactly 50 / 50), against a teacher-soft base; (2) they bought nothing on the families
they were built for (intent -.017 with SNIPS -.034; yes/no dev -.002 against a predicted +.016); (3) the three Gate 1
failures are prior / confidence shifts in exactly their layouts — intent option sets more confident on junk with
abstention intact (G2-2), the yes/no layout's third option absorbing mass on a chance-level slice (G2-3), BoolQ and
typed-decision flips (G2-7) — not competence losses; (4) the blocks that did move competence (musique32: multi-hop +.47,
extraction +.19; paws32: PAWS -.028) stay.

Expected effect (pre-register these): ood error back near .10-.12 (base share of the file 58 % -> 82 %; the r9 ood block
back to 2.8 %), condaqa .53 +/- .03, noise .11, injection as the baseline (seed 3 remains the unstable seed), PAWS about
.10, multi-hop about .7 (excluded), extraction about .45, wide_k gives back part of the -.034 (the 21-64-option views
leave with intent32), selection score about .68 (intent back to about .84): **no promotion is expected**; the generation's
purpose is a Gate-1-clean 70k mix as the base for the teacher soft-target generation (roadmap §1.2), which the evidence
now points at: every regression here is a confidence shift from hard targets, and the one block that taught a new
format (musique32) is the one that moved a family. Refuting pattern for Gen 3: ood error still > .13 with intent32 gone
means the junk confidence is not intent32's and the soft-target move is mandatory before any further data step.

If the engineer wants to keep intent32's wide_k gain instead, the alternative single change is to rebuild intent32 with
the r9 OOD view (about one item in four with a `none_of_these` option, half of those with an off-topic or junk state
whose gold is none, as `build_ood` renders it). That is predicted to clear ood only; condaqa would still fail, so it does
not produce a Gate-1-clean generation on its own.

Not recommended: teacher soft targets on the current 100k mix as the Gen 3 change — it is two changes at once relative to
the baseline (data and labels) and would leave intent32 without an abstain option, so the ood mechanism in G2-2 would
only be damped, not removed.
