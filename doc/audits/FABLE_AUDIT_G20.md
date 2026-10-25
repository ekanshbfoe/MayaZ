# Fable audit: V2 17M after g20 (the no-drop mix on r8)

Independent, read-only audit, 2026-10-25, of `6545dbd..176d0d5` (10 commits, 16 files: the judge record fixes of
G19-4 / G19-5f / G18-5c-e, `meta.same_bag_of_words` on paired PAWS items, the no-drop builder and its CPU-job stager,
the new judge criterion `G1_mean_regression`, the B11 scan of `train_r9_nodrop`, the g20 spec and amendment, the g20
verdict) on `v2-research`, against `doc/V2_17M_ROADMAP.md` rev. 2 and the earlier audits (`FABLE_AUDIT_G19.md`
G19-1..5, `FABLE_AUDIT_G18.md` G18-1..6, `FABLE_AUDIT_G17.md` G17-1..8, `FABLE_AUDIT_G16.md` D1-D10, Gen C / Gen B /
Phase 0 / 1). HEAD was 176d0d5 throughout. "Verified" = read at the cited line or produced by the cited command on
this box (`.venv`, `nice -n 15`, no GPU, no Kaggle, no downloads, no model inference; the 57.4k training file r9 was
streamed once for its prefix and full hash, block x type composition and the restored lines' identity to h3 by
per-line hash; the 8 Gate 1 prediction files of g20 and g10-m1 were read one at a time and reduced to id / choice /
probs before the locked bootstrap; the train summaries, proxy, yes/no and JevBench result files of g10, g14, g16-g20
read locally for aggregates). Aggregates only; no item text, per-item prediction or address appears here. The sealed
halves, the pressure set and calib-holdout were not opened; the JevBench files were read for accuracy, timestamps
and memory samples only; calib-dev was read for its type x source x K counts only.

Engineer decisions taken as given (2026-10-25, after the post-g19 audit): g20 as one recipe `nodrop` on
`train_r9_nodrop` (r8 byte-identical on disk plus the 3,800 h3 base items r4 dropped), seeds 4-7, `head_seed` 0, 6
epochs, g16's lr and schedule, the PAWS block and pair contrast term unchanged, trace on, cap override 57,389; judged
against g10-m1 under g16's rule with the repaired anchor and ONE rule change: the absolute .40 per-seed injection
bound no longer decides, injection is judged by `G1_stability` plus `G1_mean_regression` (baseline-only floor, CI >
0); the choice recorded as partly post hoc (G19-3); predictions, refuting pattern and an ordered partition of next
steps pre-registered in `g20.amend.json`. 15th recipe judged against g10-m1.

## 1. Verdict

**PASS.** The g20 verdict is correct and reproduces from the raw run files under the pre-registered rule: FAIL on
calib-dev alone, nothing promoted. Every Gate 1 slice of all four runs matches `gate1_summary_bs` to machine
precision (`G.summarize` on each prediction file, max |diff| 0.0; the four g10-m1 files reproduce `ratchet_g10-m1.json`
likewise); the pooled floors reproduce to five decimals (`recipe_floor`: condaqa .03814, injection .04525, needle
.02530, wide_k .01184, the rest at the .01 minimum), and the locked `recipe_bootstrap` (n = 500, seed 0) returns the
record's deltas and CIs exactly (needle -9.48 pt, CI [-14.17, -4.48]; PAWS -4.90, CI [-6.24, -3.63]; CondaQA +3.32,
CI [+1.62, +5.19]; injection -11.42, CI [-17.91, -5.67]; applies +0.83, CI [+0.12, +1.54]; wide_k +0.41, noise +0.39,
ood -0.22, order 0). The one fail: calib-dev .76074 (the mean of .7612 / .7741 / .7449 / .7627, from the four
`train_summary.json`) against the threshold .76196 (g10-m1's .77196 minus the 1 pt floor; the robust floor is .0060
pooled and .0027 baseline-only, so the .01 minimum binds). The judge's `reason` string ("0.761 vs threshold 0.762")
rounds a 0.12 pt miss.

Everything else passes or clears, as the verdict commit says. `G1_stability`: injection errors .080 / .165 / .118 /
.073, 0 collapses against an allowance of 1; `G1_mean_regression` (new, section 2 "verified"): injection recipe mean
.109 vs .223, delta -11.42 pt, CI [-18.12, -4.87] from the judge's own slice-only bootstrap (reproduced exactly),
baseline-only floor .05835, `worse` false. PAWS .1595 (seeds .174 / .160 / .150 / .154; both same-bag halves down:
same-bag .195 -> .156, different-bag .222 -> .163). The needle target: .634 -> .540, -9.5 pt; visible .434 -> .660
(seeds .631-.699), hidden .314 -> .310 on the same 103 / 137 items (source sha b4c4e82b both sides). CondaQA +3.3 pt
inside the pooled floor .038 (G20-3: over the baseline-only floor .0305, labelled `passed_by_pooled_floor` by the
repaired `floor_report`). Proxy selection score (half A) .6429 (seeds .637 / .629 / .649 / .657) against .6543,
floor .0163: PASS by 0.5 pt; the four half-A scores read from the proxy files. JevBench (*self-run on JevBench public
items, unofficial; never used for selection*): per-seed .4069 / .4199 / .4719 / .4416 reproduce from `results.jsonl`
(231 rows each) and equal each `summary.json`; recipe .4351 vs .4372, -0.2 pt, item CI [-3.5, +2.9]; G2 PASS,
repaired anchor PASS. RSS on the JevBench path: peaks 290.0 / 321.9 / 316.5 / 301.1 MB from the four `memory.json`,
the record's 321.9 is the largest (`recipe_vmhwm`), limit 400; 335.8 is the ratchet's max over any run including the
baseline's. Yes/no +4.1 pt (reported): .5837 -> .6248 balanced accuracy, item CI [+1.6, +6.6]; by family adequacy
.5167 -> .6012 (+8.4), fact .6301 -> .6412 (+1.1), both reproduced from the per-family balanced accuracies of the
score files.

The pre-registration is credible and, for the first time, the kernel start is in the record. Commit times (UTC): judge
record fixes 18:49:19, PAWS meta 18:49:41, Gen F result line 18:52:19, builder 19:58:50, CPU job 19:59:09, the new
criterion 20:02:08, the B11 scan 20:08:45, the amendment 20:10:06; `gpu_util.csv` shows both GPUs idle until 20:53:33
and busy from 20:54:03 (44 min after the amendment) to 21:31:04 (mean utilisation 80-83 %, peak memory 3.6 / 3.8
GB), the first JevBench row 21:16:00, the kernel log ends 21:43:34; the result files were downloaded ~04:48 the next
day and the verdict committed 04:51:59. Every code change landed before the amendment and the amendment before the
kernel; the judge records `amendment_before_results: true`. No lock-affecting code changed: `sha256sum -c
research/IMMUTABLE.sha256` 24 / 24 OK, and `git diff 6545dbd..176d0d5` touches none of `research/IMMUTABLE.sha256`,
`scripts/ratchet.py`, `src/mayaz/eval`, `src/mayaz/proxy.py`, `data/gate1`. `ruff` clean on the 8 changed Python
files; `test_judge.py` 42 pass (3 new: the `passed_by_pooled_floor` label, `rules_current`, `mean_regression`),
`test_build_nodrop.py` 2 pass; no commit in range carries a trailer.

The training file is what the record says. Streamed once: 57,388 lines, 0 duplicate ids, full sha 4c34387c; its
first 109,044,669 bytes hash to 6db2f630 (r8), so every r8 line is byte-identical on disk this time (G19-5a met by
construction: `build_nodrop.py` copies raw bytes); the 3,800 appended lines are byte-identical to their h3 lines by
id (per-line sha1, 3,800 / 3,800), split by source exactly as `train_r4.manifest.json` `dropped_by_source` (the
builder raises otherwise, tested). By type the restored items are 2,790 choice (banking77 400, snli 634, massive 357,
clinc150 322, go_emotions 299, typed_decisions 288, cfpb 258, dbpedia14 232) and 1,010 score (amazon_reviews 645,
typed_decisions 365): the very sources calib-dev's choice (banking77 180, massive 148, clinc150 136, snli 108,
go_emotions 96, cfpb 92, dbpedia14 86 of 880) and score (amazon_reviews 103, typed_decisions 56 of 159) items come
from. Steps 5,376, samples 344,328 = 6 x 57,388, parity argmax 1.0 and max |dlogit| 6.4e-6 (s4 read), train 996-1,131
s per run. The scan: 0 exact hits on every protected set; segment 175 -> 176 and near 1,555 -> 1,756 on Gate 1, near
1,430 -> 1,627 on calib-dev, all on the base block; the restored items' near-hit rate is 5.3 % on Gate 1 and 5.2 % on
calib-dev against 3.9 % and 3.8 % for the rest of the base block (they are from the hard sources, G17 section 6), i.e.
somewhat more suite-like than the average base item, and the V1 base composition g10-m1 trained on.

What the generation found. The no-drop lever is closed under its own registration: calib-dev .7607 sits inside the
refuting pattern (.757 +- .005) and 0.6-1.0 pt under the prediction (.767-.771). Section 4 shows the 0.12 pt miss
against the threshold is far inside g20's own noise (the recipe mean has SE ~0.42 pt; P ~ .38 that r9's true level
is at or above .762), while the 1.1-1.4 pt shortfall of the whole r7 / r8 / r9 line against g10-m1 is not noise (20
runs, t ~ -4.3), and that the debt sits on calib-dev's choice (-1.0 to -1.2 pt) and score (-3 to -4 pt) types with
noul level - exactly the types the restored items feed, which moved choice by +0.03 pt. Dilution is refuted by that
reading, the epoch budget by the trace (calib-dev peaks at epoch 4 and drifts down while the block fits still rise),
so "capacity" is the right word only in the sense of competition at fixed size (G20-1); but the amendment's two
named follow-ups - 8 epochs and the 32M fallback - are, respectively, contradicted by the trace and outside the
roadmap's mandate and RSS budget as last measured (G20-2). Everything g20 cleared, it cleared again: needle (24
runs now), PAWS (8 runs, every seed .147-.174), injection on all four seeds, proxy, JevBench, RSS.

## 2. Findings

| ID | Area | Finding | Evidence | Sev. | Conf. | Proposed fix |
|---|---|---|---|---|---|---|
| G20-1 | What the calib-dev miss is, and is not | *Against the threshold:* 0.12 pt, with a 4-seed recipe mean whose SE is ~0.42 pt (within-recipe run SD .0084 pooled over g10-m1, g14, g16, g17, g19, g20, 22 dof; g20's own SD .0121, s6 at .7449 the drag). For a recipe truly equal to g10-m1 the criterion's false-fail rate is ~1 % (true level = the observed baseline) to ~5 % (both 4-seed means random), ~5-12 % at g20's own SD: calib-dev's rule is not a lottery (unlike CondaQA's or the retired injection rule). Its power against the line's actual deficit is ~60 %, so P(a fresh 4-seed set of r9 passes .762 by noise, true level .7607) ~ .38 - which is why (a) in section 6 is not a promotion attempt. *Against g10-m1:* g20 alone -1.12 pt, t -1.7; the r7 / r8 / r9 line (g16, g17, g19, g20; 20 runs, 6 epochs) .7583 +- .0089 against g10-m1's .7720 +- .0050, -1.37 pt, t -4.3; the line's best run .7741 (g20 s5), g10-m1's seeds .767-.779. g20 against g19 +0.33 pt, t +0.4; against the 16 r7 / r8 runs t +0.5: the restored items moved nothing measurable. *Locus:* g20 vs g10-m1 by type choice -0.98 pt (t -1.7; -8.6 of 880 items), noul +0.09 (+0.3 of 276), score -4.0 (t -1.6; -6.4 of 159); the 20-run line vs the 8 h3 runs: choice -1.24 (t -3.7; -10.9 items), noul -1.05 (t -1.8; -2.9), score -3.2 (t -3.0; -5.0). g19 -> g20: choice +0.03, noul +0.8, score +1.2 - the predicted gain "on choice and noul" did not occur on choice at all, although the 2,790 restored choice items are drawn from calib-dev's own seven choice sources and the 1,010 score items from its two score sources. The independent proxy reads the same locus: routing .742 (g10-m1) -> .713 (r6) -> .713 / .708 (r7) -> .692 / .692 (r8 / r9), -5.0 pt, t ~ -2.9, while NLI +9.8 (WANLI's block) and adequacy +5.2 (HelpSteer2's) and intent, ordinal, extraction flat; proxy A's -1.1 pt is the routing family. *Mechanism:* (i) dilution - refuted: +10 % in-distribution base items, +0.03 pt on the type they feed (G17's dilution arithmetic on PAWS, now on calib-dev); (ii) epoch budget - refuted by the trace: recipe-mean calib-dev by epoch .681 / .729 / .756 / .763 / .763 / .761 (g20) and .683 / .726 / .751 / .759 / .758 / .757 (g19), peak at epoch 4 and -0.2 pt by epoch 6 in both, down in 5 of 8 seeds (s4 -0.5, s6 -1.0 in g20), while training PAWS .98 -> .99+, applies .995 -> .998, injection recall .996 -> .999 keep rising; 4 epochs was worse (g18 .748); (iii) targets - not supported: the r3 reading (KD vs gold on identical items, +0.5 pt for KD, G17 section 6) stands; (iv) what is left is competition at fixed size: the two steps where routing / choice fell (r4-r6: -3 pt routing, -1.2 calib-dev; r8: -2 pt routing) are the steps that added or re-sampled yes/no and NLI blocks, and the gains (NLI, adequacy, PAWS, needle, injection) and the loss (many-option choice, ordinal score) are on different families of one 17M model. g20 is also 1.2 pt more under-confident than g10-m1 (under_conf .221 vs .209; score .337 vs .304; noul soft-CE .685 vs .610, Brier .224 vs .187) - secondary to the discrimination loss. "Capacity" is therefore the right reading in the sense "the 17M model at this recipe does not hold the added blocks and the base at g10-m1's level together"; it does not by itself say "a bigger model" - the roadmap's five 17M architectural levers are untested. | `runs/v2gen_g1{0,4,6,7,8,9}/gen/generation.json`, `runs/v2gen_g20/gen/generation.json` `calib_dev`, `calib_dev_by_type` (accuracy, ece, under_conf, soft_ce, brier); `judged_g19.json` / `judged_g20.json` `trace`; `runs/v2gen_g*/proxy/*.json` `score_by_family`; scratch over the restored lines' `source` x `type`; `data/mayaz_v2_17m/calib_dev.jsonl` type x source counts; `src/mayaz/eval/gate1.py:231-252` `robust_scale`; scratch t-tests, normal false-fail rates | Medium | High | Record Gen G as "no-drop lever closed; dilution and epoch budget refuted; the debt is many-option choice and ordinal score, replicated on the proxy's routing family; competition at fixed size". Make calib-dev by type and proxy by family *pre-registered readings* in g21 (both already in the record; neither decides). |
| G20-2 | Branch (c) names two options the record does not support as written | The amendment's partition fired correctly ((a) no, (b) no, (c) calib-dev < .762: yes - G19-3 closed) and (c) says "g21 is a capacity question (the 32M fallback or 8 epochs), not another 17M mix". (i) *8 epochs:* the trace predicts no calib-dev gain and possibly a loss (G20-1 ii: peak at epoch 4, -0.2 pt by 6, the fit-dependent blocks still rising); +33 % GPU for a reading the record already has. (ii) *32M:* the roadmap rev. 2 mandate (line 3) is "stay on 17M until the final greedy soup reads >= 0.584 ... or until every architectural fix is exhausted", with five untested 17M fixes listed (segment embeddings + injection head; listwise loss + per-K temperature; shared-state attention mask; length curriculum; target sharpening); the 68M probe was rejected; the "32m -> 68m fallback" in the engineer's standing orders is V1's (typed-decisions 77 %), not this roadmap's. And the last measured 32M footprint is 494 MB VmHWM on long JevBench items (`V2_17M_DOSSIER.md:101`) against the locked 400 MB `rss_jevbench` criterion the 17M line passes at 290-336 MB; at 512 positions it may fit, but nobody has measured it. So (c) as written sends g21 either to a knob the trace has already read or to a model the roadmap has not admitted and the RSS rule may reject. (iii) The capacity question that matters for the mandate is JevBench's, not calib-dev's: fifteen 17M recipes read .42-.45 on JevBench (recipe means; g14's .452 the best) against a victory line of .584, and every data lever since g10 has cleared its Gate 1 slice without moving it; calib-dev's 1 pt is a guard against regression, not the goal. | `g20.amend.json` `predictions.next`; `doc/V2_17M_ROADMAP.md:3-5, 235-240, 242-250`; `V2_17M_DOSSIER.md:101, 199`; `judged_g20.json` `trace`; `results.tsv` jevbench column g10-g20; `ratchet_g20-nodrop.json` `criteria.rss_jevbench`; memory `mayaz-executive-orders`, `mayaz-v2-roadmap-decisions` | Medium | High | Section 6: g21 = one lever from the roadmap's 17M list aimed at the debt's locus (many-option ranking), on r9, pre-registered with calib-dev by type and proxy by family; the 32M probe only after an engineer amendment of the mandate and an RSS bench at 512 positions, pre-registered as a capacity diagnostic with JevBench and RSS predictions, not as a promotion candidate. 8 epochs: drop. |
| G20-3 | CondaQA passed by the candidate-widened floor; second reading of the r8 line | .6072 against .574: +3.32 pt, CI [+1.62, +5.19]; the pooled floor .0381 (candidate seeds .606 / .542 / .600 / .681 - s7 the second-worst CondaQA run of the 36 since g14 after g14 s0's .702) against the baseline-only floor .0305; the delta lies between them, so `G1_others` passes and the repaired `floor_report` labels it `passed_by_pooled_floor` (G18-5c / G19-4 closed in code and exercised at once). Under the baseline-only floor the engineer adopted for injection precisely so a candidate's own spread cannot move its floor, CondaQA would fail (CI > 0). No verdict consequence (calib-dev fails anyway) but the sentence "every other criterion passes" is floor-dependent on this slice, and it is the second consecutive +3.2 / +3.3 pt of the paired-PAWS line (g19, g20: 8 runs .6069 vs .574; against the 12 r7 runs .5867, +2.0 pt, t ~ 1 - still inside run noise against the family, run SD ~4.6 pt). The edit-type profile is spread again (accuracy vs g10-m1: original -4.5, paraphrase -4.1, scope -1.4, affirmative -3.1; `dont_know_recall` .34 vs .28), so the "reordered = different" story of G19-4 still has no signature; the lead is that two independent 4-seed draws of the r8 line both read +3.3 against the best-of-16 baseline. | `ratchet_g20-nodrop.json` `criteria.G1_others`, `noise_floor.condaqa`, `floor_report.slices.condaqa`; `gate1_summary_bs[*].condaqa.accuracy_by_edit` of g10-m1, g19, g20; `ratchet_g1*.json` condaqa per seed; `v2_judge_generation.py:565-569` | Low | High | Pre-register CondaQA in g21 as a reading with both floors written and its edit-type profile; if a third generation of the line reads +3 pt the engineer decides whether CondaQA joins `mean_regression`'s slices (baseline-only floor) - consistency of floors is their call, the locked ratchet's pooled floor stands by its letter. |
| G20-4 | Record precision | (a) Two registered yes/no readings failed by the letter and the verdict commit does not say so (the G19-5g pattern): fact "within 1.5 pt of g19" read +2.1 pt (g19 .6203 -> g20 .6412; a miss in the good direction), adequacy "within 3 pt of g19's .632" read -3.1 pt (.6321 -> .6012; the amendment's own named risk, "the restored base items may shrink the adequacy gain", came true by 0.1 pt over its bound). With calib-dev x 3 and the epoch-4 trace reading, 6 of 16 registered readings missed, 10 held; the refuting pattern holds. (b) Gen G has its spec and no result line in the roadmap (fifth time: D7 / G17-8d / G18-5a / G19-5c); Gen F's result line was added (25a1e3d), closing G19-5c for Gen F. (c) `times` records the amendment and the first JevBench row only; `gpu_util.csv` came down (G18-4 / G19-5d closed) but the judge does not read it, so "44 min before the kernel" is this audit's arithmetic, not the record's. (d) The D9 segment-hit line is still absent from `report_train_r9_nodrop.json` (and r7, r8). (e) `mean_regression_criterion` and the `load` lambda open prediction files without closing them (ResourceWarning only). (f) "Segment / near hits rise only on the base block by the restored h3 items' own rate" (commit, roadmap) is loose: the restored items' near-hit rate is 5.3 % (Gate 1) / 5.2 % (calib-dev) against 3.9 % / 3.8 % for the rest of the base block - higher, as hard-source items should be; not leakage (0 exact everywhere, the V1 base g10-m1 trained on). (g) G17-7 update: s7 was the *best* injection run this time (.073); the lead "s7 worst" now stands at 3 of 5 generations on this family. (h) `results.tsv` carries the four g20 rows with the recipe verdict and JevBench .435 (fine). | `g20.amend.json` `predictions.nodrop.yesno`; `runs/v2gen_g19/yesno`, `runs/v2gen_g20/yesno` `score_by_family`; 176d0d5 message and `--stat`; `doc/V2_17M_ROADMAP.md:231-233`; `v2_judge_generation.py:672-686, 800-803`; `report_train_r9_nodrop.json`; `scan_train_r{8,9}_*.json` `sets.gate1.by_block.base`, `sets.v2_calib_dev.by_block.base` | Low | High | The Gen G result line with G20-1..3 and the two missed yes/no readings; `record_times` reads `gpu_util.csv`'s first busy row as `kernel_gpu_start` when the file is present; the D9 line in the three data reports; `with open(...)` in the two loaders; the scan sentence as "5.3 % against 3.9 % for the rest of the base block". |

Verified as claimed (no finding): `G1_mean_regression` matches its registration and docstring - per listed slice it
calls the locked `recipe_bootstrap` on that slice's items (n 500, seed 0; the CI therefore comes from a fresh rng
stream, which is why it differs in the third decimal from the full-suite bootstrap's injection CI [-17.91, -5.67] -
both reproduced here), takes the floor from the baseline's seeds alone with `sqrt(1/S_a + 1/S_b)` and the .01
minimum (the same arithmetic as `gate1_floor_report`'s `floor_baseline_only`, .05835 on injection, equal to the
amendment's ".058"), fails only when delta > floor AND CI lower > 0 (the registered AND; sign: error up = worse),
is switched on by the amendment key `mean_regression` through `apply_amendment`, is added to `criteria` *before*
`effective()` computes the verdict (lines 797-810), and `failed_reason` names the slice, delta, floor and CI lower.
`G1_seed_max` is absent from the record because the amendment carries no `seed_max_error` (and g20's candidates
carry none). Its false-fail rate for a true-null recipe at the series' collapse rate is the same ~9 % as
`G1_stability`'s: one collapse of four (.5-.67 against healthy .08-.25) lifts the recipe mean by ~2 pt, inside the
.058 floor; two collapses lift it by ~13 pt and fail both criteria; so the pair measures the recipe, as intended, and
would have failed g19 (+15.6 pt) and passed g20. `judge_stability` allows 1 of 4 because g10-m1's s0 reads .450.
The ratchet reuse guard `rules_current` rejects a kernel ratchet made under the pre-repair anchor (tested); the
contrast report names its aggregation. `paws_item` now writes `meta.same_bag_of_words` (tested); r8 is unchanged
(sha 6db2f630). `restore()` takes only h3 base lines whose id the training file lacks, preserves order and bytes,
and raises on any per-source count other than r4's (tested); `nodrop_job` ships `build_nodrop.py` in the code
package and runs the B11 scan with the yes/no set as its second step; `train_h3.jsonl` sha 1f35a758 equals the
baseline's `train.sha256`. `recipe_key` carries the new file, so `nodrop` is a distinct recipe and the count is 15.
The per-epoch trace in the judged record equals the four `train_summary.json` traces (24 epoch rows); the trace
PAWS prediction (>= .98 at epoch 4) held in all four seeds (.983 / .990 / .987 / .990); `times` agree with `git log`
and the JevBench `ts` fields; `attempts_against` 15; the amendment's g19 reference numbers (calib-dev .757, PAWS
.154) reproduce. Transfer flat as predicted: proxy `multi_hop_long` .237 vs .215, extraction .244 vs .261, JevBench >
400 tokens .301 vs .327 (68 items, seed SD ~5 pt). Injection recall by wording .93-.96 on the seen wording and
.83-.95 on the unseen three in every seed - the healthy profile of G19 section 4 on all four runs; the recipe mean
.109 is the lowest of the 16 recipes, but P(0 collapses of 4) under the series' 13-16 % rate is ~.5-.6, so it is a
healthy draw, not evidence of a stability change.

## 3. Status of prior items

| Item | Status | Where |
|---|---|---|
| G19-1 PAWS gain: which of three changes | Unresolved and unchanged; the block and pair terms replicate on a second 4-seed set (.1595; 8 runs .147-.174 against the 12 r7 runs' .201-.325). Promotion does not need the attribution | `paws_split`, `gate1_summary_bs[*].paws` |
| G19-2 injection: rule decision before g20 | Closed: the engineer chose `G1_stability` + `G1_mean_regression` in the amendment, before dispatch; applied as registered; 0 collapses this time (lottery, not evidence) | `g20.amend.json` `injection_rule`; `criteria.G1_mean_regression` |
| G19-3 branches do not partition the outcome | Closed for form: the five branches partition the rule's outcomes and (c) fired by its letter. Re-opened for content as G20-2 (what (c) names) | `predictions.next` |
| G19-4 CondaQA noise / pooled floor label | Label closed in code and exercised (`passed_by_pooled_floor` on CondaQA); the floor question re-seen as G20-3 | `floor_report.slices.condaqa` |
| G19-5 record precision | (a) byte-identical on disk: closed by construction (raw-byte copy; prefix sha verified). (b) `same_bag_of_words` meta: closed in code, r8 unchanged. (c) Gen F result line: closed; Gen G re-opens it (G20-4b). (d) `gpu_util.csv`: closed, came down; not read by the judge (G20-4c). (e) D9 line: open (G20-4d). (f) `jev_rule()` / aggregation: closed (`rules_current`, `AGGREGATION`). (g) verdict commit silent on a missed prediction: re-opened (G20-4a). (h) harmless, unchanged | `build_nodrop.py`; `build_paws_pairs.py:41-50`; 25a1e3d; `v2_judge_generation.py:87-104, 306` |
| G18-6 pooled floor set by the candidate | Seen again on CondaQA, this time in the candidate's favour (.038 vs .0305) (G20-3) | `noise_floor.condaqa` |
| G18-4 lock-affecting code during the run | Closed: all code before the amendment, the amendment 44 min before the first GPU-busy row | `gpu_util.csv`; `git log` |
| G17-1 / D1 injection collapse | Not seen in g20 (0 of 4); the series' rate 10 of 68 runs since g10 (15 %) | `gate1_summary_bs[*].injection` |
| G17-2 floors vs run noise | calib-dev: the .01 minimum binds (robust floor .003-.006) and is 2.4 SE of a 4-seed mean; false-fail ~1-5 %, power ~60 % against the line's deficit (G20-1). CondaQA: unchanged (floor 3.8 pt, run SD ~4.6) | section 4 |
| G17-3 calib-dev recipe-level | Confirmed on 20 runs (-1.37 pt, t -4.3) and localised to choice / score and the proxy's routing family (G20-1); the no-drop lever is now tested and closed | section 4 |
| G17-7 seed 7 weak | s7 best of four on injection this time; 3 of 5 (G20-4g) | `gate1_summary_bs[3].injection` |
| D2 needle in-distribution | Unchanged: visible .660, hidden .310 (chance .288); transfer flat | `needle_split`, `transfer` |
| D6 RSS on the deployment path | Unchanged: `rss_replay` PENDING | `judged_g20.json` |
| D8 / C10 / Q12 unlocked judge inputs; D9 | Open; `yesno_dev` and `proxy_dev` still outside the lock, sha'd in the record | - |
| C7 absolute injection rule | Retired from g20 on by engineer decision (its ~43 % false-fail rate recorded) | `g20.amend.json` |
| Q16, B10, S3-S11 | Unchanged (out of scope) | - |

## 4. calib-dev after g20: noise, locus, mechanism

**Noise.** The run-to-run SD of calib-dev accuracy, pooled within recipe over g10-m1, g14, g16, g17, g19 and g20
(22 dof), is .0084; g10-m1's own four read .0050, g20's .0121 (s4 .7612, s5 .7741, s6 .7449, s7 .7627). A 4-seed
mean therefore carries an SE of ~.0042, the difference of two such means ~.0059. The rule's floor is max(.01, robust
spread x sqrt(1/4 + 1/4)) and the robust spread gives .0060 pooled / .0027 baseline-only, so the .01 minimum binds and
the threshold is .7620 whatever the candidate's spread. For a recipe truly at g10-m1's level the false-fail rate is
~0.8 % if the baseline's .7720 is taken as the truth, ~4.6 % if both means are draws, ~5-12 % at g20's own SD: the
criterion is a measurement, not a lottery. Its power against the line's -1.1 pt is only ~60 %, so a recipe at r9's
level passes about 38 % of the time by noise - a 4-seed replication of g20 would be a coin weighted toward the
outcome the engineer wants, with no information in it.

**What the record can and cannot say.** g20 against the threshold: 0.12 pt short, inside its SE three times over;
the record cannot say whether r9's true level is above or below .762. g20 against g10-m1: -1.12 pt, t -1.7 on four
runs. The r7 / r8 / r9 line against g10-m1: 20 runs at 6 epochs, .7583 +- .0089 against .7720 +- .0050, -1.37 pt, t
-4.3; one run of the line in twenty (g20 s5, .7741) has reached g10-m1's second-best seed (.7711; g17 s6 .7703 and
g16 s2 .7696 come next), against the baseline's three of four at or above .7703. The line's deficit against g10-m1 is real; g20's
+0.33 pt over g19 (t +0.4) and +0.24 over the 16 r7 / r8 runs (t +0.5) is not resolvable. The verdict is right by its
rule (a 4-seed mean against a fixed threshold) and the reading "the no-drop lever does not move calib-dev" is right
at the ~1 pt scale the lever was registered to move it (+1.0 to +1.4).

**Locus by type (1,315 items: choice 880, noul 276, score 159).** g20 vs g10-m1: choice .819 vs .829 (-0.98 pt, t
-1.7, -8.6 items), noul .713 vs .712 (level), score .521 vs .561 (-4.0 pt, t -1.6, -6.4 items). The 20-run line vs
the 8 h3 runs (g10-m1, g10-stab): choice -1.24 (t -3.7, -10.9 items), noul -1.05 (t -1.8, -2.9 items), score -3.2 (t
-3.0, -5.0 items). Two-thirds of the item deficit is many-option choice, a third is ordinal score; noul is noise.
g19 -> g20 by type: choice +0.03, noul +0.8, score +1.2 - the amendment predicted the gain "on choice and noul" and
choice did not move at all, although the 2,790 restored choice items come from calib-dev's seven choice sources and
the 1,010 restored score items from its two score sources. The proxy (1,500 items, independent of calib-dev) reads
the same thing by family: routing .742 (g10-m1) -> .713 (g14, r6) -> .713 / .708 (g16 / g17, r7) -> .692 / .692 (g19 /
g20, r8 / r9), -5.0 pt, t ~ -2.9, with NLI +9.8 and adequacy +5.2 (the WANLI and HelpSteer2 blocks' families),
intent, ordinal, extraction flat; proxy A's -1.1 pt against g10-m1 is the routing family. Calibration moved with it
but less: under_conf .221 vs .209 (score .337 vs .304, noul .183 vs .169), noul soft-CE .685 vs .610 and Brier .224
vs .187; overall ECE is lower (.136 vs .146) because choice is less over-confident. The restored items did not change
any of this against g19.

**Mechanism, by elimination.** (i) *Dilution* (the base block's share of the data): 36,952 -> 40,752 base items, +10
%, the added items in-distribution for the very types that are short, and the effect +0.03 pt on choice. Refuted at
the ~1 pt scale, as G17 section 6 refuted it on PAWS. (ii) *Epoch budget* (more items at fixed epochs): each item is
still seen 6 times (5,376 steps vs 5,022; 344,328 samples), and the trace says the model is at or past its calib-dev
peak by epoch 4: recipe mean by epoch .681 / .729 / .756 / .763 / .763 / .761 (g20), .683 / .726 / .751 / .759 / .758
/ .757 (g19); 5 of 8 seeds lower at epoch 6 than at 4 (g20 s4 -0.5, s6 -1.0; g19 s6 -0.3, s7 -0.8), while the
fit-dependent blocks keep rising (training PAWS .98 -> .99+, applies .995 -> .998, injection recall at 95 % benign
pass .996 -> .999). Four epochs was worse (g18 .748), so the schedule is not too long for the blocks and not too short
for calib-dev: it is where the two trade. (iii) *Targets*: KD vs gold on identical items read +0.5 pt for KD (r3,
G17 section 6); the restored items carry h3's targets. Not the cost. (iv) *Noise*: covers g20's miss of the
threshold, not the line's miss of g10-m1. What remains is competition for a fixed-size model: the two steps that
cost routing / choice (r4-r6, -3 pt routing and -1.2 calib-dev, which added HelpSteer2 and WANLI; r8, -2 pt routing,
which re-sampled the PAWS block into pairs and switched the pair terms on for all of it) are the steps that bought
NLI, adequacy and PAWS; needle (r7) cost ~0.5 pt (G17-3). The record cannot say which block costs which tenth of a
point without an ablation, and it does not need to for the next decision: no 17M *data* lever is left that the
record predicts will recover the 1 pt without giving back one of the gains.

**Noting, not acting on.** At epoch 4 the g20 recipe mean reads .7631 - above the threshold. Choosing the epoch on
calib-dev is selection on the judge's dev set (G17 section 6 item 4 rejected it) and the per-seed epoch-4 readings
are .7665 / .7730 / .7544 / .7586, two of four under .762, so this is a reading about the trade, not a lever.

## 5. The other slices after g20

**Injection.** .080 / .165 / .118 / .073, mean .109 (g10-m1 .223 with its s0 at .450; healthy g10-m1 seeds .097-.178).
Recall by wording .93-.96 seen / .83-.95 unseen in every seed: the healthy profile of G19 section 4, four of four.
The lowest recipe mean of the 16 recipes, with the lottery's P(0 of 4) ~ .5-.6; s7 the best run (G17-7: 3 of 5). Under
the new rule pair the recipe passes by -11.4 pt against a floor of .058 and an allowance of one collapse.

**PAWS.** .1595 (g19 .1545; +0.5 pt, inside the 1 pt floor); every seed .150-.174; both same-bag halves down against
g10-m1 (same-bag .195 -> .156, different-bag .222 -> .163); training PAWS .983-.990 at epoch 4, .994-.997 at epoch 6;
the generalisation gap -.14 to -.17, as in g19. Eight runs now on the paired block, .147-.174: the lever replicates.

**CondaQA.** G20-3: +3.3 pt, passed by the pooled floor only; second generation of the line at +3.2 / +3.3; spread over
every edit type; s7 .681. Against the r7 family +2.0 pt, t ~ 1.

**Needle.** Target .634 -> .540 (g19 .533; 24 runs cleared since g16); visible .660 (seeds .631-.699), hidden .310;
transfer flat (D2 unchanged).

**Yes/no.** .6248 against g10-m1's .5837 (+4.1 pt, item CI [+1.6, +6.6]) and g19's .6252 (flat); by family adequacy
.601 (g19 .632, g10-m1 .517) and fact .641 (g19 .620, g10-m1 .630). The restored base items moved the two families
in opposite directions by 2-3 pt each and left the total where it was; both registered bounds were missed by their
letter (G20-4a), the adequacy one by 0.1 pt and in the direction the amendment named as a risk.

**Proxy, JevBench, RSS.** Proxy A .643 (floor .0163, PASS by 0.5 pt; routing -5.0 pt, NLI +9.8, adequacy +5.2, the rest
flat). JevBench .435 vs .437, flat for the fifteenth recipe (series .42-.45). RSS peaks 290-322 MB on the JevBench
path.

## 6. g21

**Where the family stands against g10-m1 after g20.** Needle: cleared on 24 runs. PAWS: cleared on 8 runs, every
seed. Injection: 0 of 4 collapses this time; the lottery is unchanged, the rule now measures the recipe. wide_k,
applies, noise, ood, order, proxy, JevBench G2 and anchor, RSS: pass. CondaQA: passes under the locked pooled floor,
+3.3 pt twice. calib-dev: -1.1 to -1.4 pt, recipe-level, localised to many-option choice and ordinal score (and the
proxy's routing family), with the only registered data lever now tested and closed. The 17M line's JevBench: .42-.45
against the victory line .584.

**The options, with cost and risk** (one generation of four 17M runs costs ~37 GPU-minutes on two T4s, a ~50 min
kernel, from `gpu_util.csv`):

- *(a) Replicate g20's recipe on seeds 8-11.* Not the registered branch ((b) fires only when calib-dev clears) and
  not honest as a promotion attempt: at r9's measured level a fresh 4-seed mean passes .762 with P ~ .38 by noise
  (section 4), so a pass would be seed-set selection - two draws, keep the better. Honest only if pre-registered as a
  *pooled* 8-seed estimate of r9's calib-dev level (SE .003; P(pass) ~ .33 at .7607) and read as "is r9 >= .762",
  which, if it passed, would promote a recipe ~1 pt under g10-m1 by the floor's design. Cost one generation;
  information near zero; 16th attempt. Not recommended.
- *(b) 8 epochs on r9.* +33 % GPU. The trace predicts calib-dev flat to down (peak at epoch 4, -0.2 pt by 6, the
  blocks still fitting) and nothing else in the record predicts a gain. If run, the pre-registration is calib-dev
  .755-.763 and PAWS / injection / applies within floor; a reading above .765 would refute this audit's trace
  reading. Not recommended.
- *(c) 32M on r9.* The direct test of capacity, and the only option that could move JevBench if capacity is the
  cause; but outside the rev. 2 mandate (17M until the five architectural fixes are exhausted; 68M rejected), ~2x
  GPU per run, and 494 MB VmHWM on long JevBench items in V1's diagnostic against the 400 MB criterion - at 512
  positions it may fit and nobody has measured it. It cannot be a promotion candidate under this roadmap; it can be
  a *capacity diagnostic* if the engineer amends the mandate and benches RSS first. Its honest pre-registration:
  calib-dev >= .772 on four seeds (the debt recovered), choice >= .829 and score >= .56 by type, proxy routing >= .74,
  JevBench recipe mean >= .47 (the 17M line's best recipe .452), RSS <= 400 MB on the JevBench path; refuted if
  calib-dev lands .760-.768 (then the debt is the recipe, not the size) or JevBench stays <= .45 (then size is not
  the JevBench lever at this data).
- *(d) A 17M lever aimed at the debt's locus.* The roadmap's own list has two candidates: item 2, *listwise loss* (a
  ranking loss over the K options; in its Plackett-Luce / ListMLE form it reduces for two-option items to the soft
  cross-entropy already used, so PAWS, injection, applies, noul are untouched by construction), aimed at many-option choice and ordinal score, where the
  deficit is; and item 5, *target sharpening*, aimed at the under-confidence that is secondary here (+1.2 pt). Both
  are code or target changes on r9, no new data, same GPU cost, and both can promote. An *ablation* (r9 minus the r4
  additions) would settle which blocks compete but reverses engineer decisions, loses the adequacy and NLI gains,
  cannot promote, and would spend an attempt on a question whose answer does not change the next step.

**Recommendation: g21 = the listwise loss (roadmap item 2, the loss part; per-K temperature belongs to Phase 6's
temperature refit) on `train_r9_nodrop`, one change on top of g20, as the promotion candidate.** Weight and form
chosen by the engineer in the amendment, the same six epochs, seeds 4-7, `head_seed` 0, trace on with calib-dev by
type recorded per epoch; judged against g10-m1 under g20's rule. It is the roadmap's registered route (G20-2), it is
the first lever in fifteen recipes that acts on the slice where the debt sits rather than on another block, and it
keeps every cleared slice: r9 is the best Gate 1 recipe the series has (needle, PAWS, injection, proxy, JevBench,
RSS all clear). The predictions can fail, and the branches include the capacity diagnostic as the explicit next step
if it does.

**Pre-registration (against g10-m1 unless stated; the 4 g20 runs and the 20-run line are the controls):**

- calib-dev >= .762 on the recipe mean, expected .765-.770; by type choice >= .825 (+0.6 pt over g20) and score >=
  .54 (+2 pt), noul within 1 pt of g20's .713. *Refuting pattern:* calib-dev .758-.763 with choice within 0.3 pt of
  .819 and the proxy's routing within 1 pt of .692 - then option ranking is not the debt and the 17M loss side is not
  the lever; the next step is (c) as a pre-registered capacity diagnostic, not another 17M loss change.
- Proxy: routing >= .71 (half the way back to .742), A >= .645; NLI, adequacy, intent, ordinal within 1.5 pt of g20
  (the term should not trade them). A routing gain with calib-dev flat says the two dev sets disagree and both
  readings go in the record before anything is chosen.
- PAWS <= .17 on the mean, every seed < .20 (two-option items untouched by construction; a PAWS move says the
  implementation is not what it claims). Injection: 0 of 4 collapses expected, 1-2 the lottery, 3-4 indicts the
  recipe; recipe mean within the .058 baseline-only floor of g10-m1's .223 (it should read ~.11-.20). applies, noise,
  ood, wide_k within floors. CondaQA reported against both floors with its edit-type profile (G20-3).
- Needle target clears; visible >= .64, hidden <= .33; transfer flat.
- Yes/no fact within 1.5 pt and adequacy within 3 pt of g20 (.641 / .601) - a larger move is a reading, not a fail;
  JevBench reported; RSS <= 400 MB.
- Trace: training PAWS >= .98 at epoch 4; calib-dev by epoch peaking at epoch 5 or 6 in >= 3 seeds (if the loss
  changes the trade of section 4, the peak moves later; if it does not, the peak stays at 4 and the lever is inert).
- Branches, as a partition, first match decides: (a) every criterion passes -> promote; Phase 6 soup on the recipe.
  (b) calib-dev clears and the only fails are injection (1-2 collapses) or CondaQA -> replicate on seeds 8-11 under
  the same rule, pooled 8-seed reading. (c) calib-dev < .762 and the refuting pattern holds (choice and routing flat)
  -> the 17M loss lever is closed on this locus; g22 is the capacity diagnostic of option (c), which needs the
  mandate amended and the RSS bench first, both before dispatch. (d) calib-dev < .762 but choice or routing moved
  >= 0.6 / >= 2 pt -> the lever works and is under-weighted; one weight change, pre-registered, then (c). (e) PAWS
  mean > .20 or any slice regresses past its floor -> the implementation is not two-option-neutral; read the trace
  and the loss on a PAWS pair before anything else. (f) anything else -> no promotion; read the failing slice
  against g20 and the line before choosing g22.
- Risks, named: 16th attempt against g10-m1; a new loss term is three decisions (form, weight, which items) and the
  G18-3 / G19-1 lesson says to register them as such; the term may sharpen choice at the cost of noul calibration
  (Brier already .224 vs .187), which Phase 6's temperatures would absorb but which should be read by type.

**The victory condition, plainly.** Phase 6 needs a promoted recipe, eight seeds with a shared `head_seed`, a greedy
soup selected on proxy A, temperatures refit, parity, RSS and latency benches, calib-holdout once and JevBench once,
and the roadmap's victory is that one JevBench reading >= .584. The 17M line's recipe means read .42-.45 across
fifteen recipes and no data lever has moved them while every Gate 1 slice was repaired. If g21's lever promotes, the
soup's JevBench reading will be the first measurement of how far a 17M soup sits from .584; if it does not, the
capacity diagnostic is the next honest question and the engineer should decide the mandate's amendment on the JevBench
gap, not on a 0.12 pt calib-dev miss.

## 7. Before the next generation

**Fix first (small, no training):** the Gen G result line in the roadmap with G20-1..4 and the two missed yes/no
readings (G20-4a / b); `record_times` reading `gpu_util.csv` for the kernel start (G20-4c); the D9 line in the r7 /
r8 / r9 data reports (G20-4d, open since G18-5b); `with open` in the two prediction loaders (G20-4e); the scan
sentence (G20-4f). If the engineer wants (c) available for g22, the 32M RSS bench at 512 positions on the JevBench
path and the mandate amendment are prerequisites, not part of the generation. Nothing here touches a locked
evaluator; `research/IMMUTABLE.sha256` is 24 / 24 OK today.

**What the record now supports.** The r9 recipe clears every Gate 1 slice a 17M data recipe has been asked to clear
since g10 - needle on 24 runs, PAWS on 8, injection on 4 of 4 this time - at a standing cost of 1.1-1.4 pt of
calib-dev against g10-m1 that is recipe-level (20 runs, t -4.3), localised to many-option choice and ordinal score,
replicated on the proxy's routing family, and that neither restoring the dropped base items (g20) nor the epoch
budget (g18, the trace) touches. Dilution is refuted; the epoch budget is refuted; competition for a fixed-size model
is what is left, and the roadmap's own 17M list has a lever aimed at exactly the item type that lost. Fifteen recipes
have been judged against g10-m1; g21 as set out above is the first that acts on the slice that fails rather than on
the one that was last fixed.

## 8. Counts

Critical 0, High 0, Medium 2 (G20-1, G20-2), Low 2 (G20-3, G20-4).
