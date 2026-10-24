# Fable audit: V2 17M after g19 (the paired PAWS block)

Independent, read-only audit, 2026-10-24, of `4e9c1d5..6545dbd` (9 commits, 18 files: the paired PAWS builder and
its CPU-job stager, the pair contrast term in `src/mayaz/train/aux.py` / `loop.py`, the builder's same-bag-of-words
balance and Gate 1 overlap exclusion, the judge's `paws_split`, the g19 spec and amendment with the build manifest
and overlap scan, the g19 verdict) on `v2-research`, against `doc/V2_17M_ROADMAP.md` rev. 2 and the earlier audits
(`FABLE_AUDIT_G18.md` G18-1..6, `FABLE_AUDIT_G17.md` G17-1..8, `FABLE_AUDIT_G16.md` D1-D10, Gen C / Gen B / Phase
0 / 1). HEAD was 6545dbd throughout. "Verified" = read at the cited line or produced by the cited command on this box
(`.venv`, `nice -n 15`, no GPU, no Kaggle, no downloads, no model inference; the 53.6k training files r8 and r7 were
each streamed once for block, cgroup, balance and identity aggregates and once more for the PAWS rows' same-bag
reading; the 8 Gate 1 prediction files of g19 and g10-m1 were read one at a time and reduced to id / choice / probs
before the locked bootstrap; the injection rows of 14 runs read once each for score distributions; the yes/no,
proxy and JevBench result files of g10, g17, g18, g19 read locally). Aggregates only; no item text, per-item
prediction or address appears here. The sealed halves, the pressure set and calib-holdout were not opened; the
JevBench files were read for accuracy and timestamps only.

Engineer decisions taken as given (2026-10-24, after the g18 trace and the post-g18 audit): g19 as one recipe
`pawspair` on `train_r8_pawspair`, seeds 4-7, `head_seed` 0, 6 epochs, g16's lr and schedule, the pair contrast
term (weight .5, margin 2 nats, cgroups with prefix `paws|` only), the per-epoch trace recorded only; the paired
block balanced 50 / 50 on gold x same-bag-of-words and built without any PAWS-Wiki row that overlaps a Gate 1 item
(G18-3); judged against g10-m1 under g16's rule with the repaired anchor; the arm recorded as post hoc (G18-1) and
as a mechanism test that cannot promote on calib-dev; the predictions, refuting pattern and next steps of
`g19.amend.json`. 14th recipe judged against g10-m1.

## 1. Verdict

**PASS.** The g19 verdict is correct and reproduces from the raw run files under the pre-registered rule: FAIL,
nothing promoted. Every Gate 1 slice of all four runs matches `gate1_summary_bs` to machine precision (`G.summarize`
on each prediction file; the four g10-m1 files reproduce `ratchet_g10-m1.json` likewise); the pooled floors
reproduce to four decimals (`recipe_floor`), and the locked `recipe_bootstrap` (n = 500, seed 0) returns the
record's deltas and CIs exactly. The three fails are as recorded. (i) `G1_stability`: injection errors .248 / .088 /
.515 / .667, two seeds over .40 against an allowance of 1 (g10-m1 itself has one of four over .40, s0 at .450, so
`allowed_b` = ceil(.25 x 4) = 1); the amendment's absolute rule (`G1_seed_max`, no seed over .40) fails on the same
two seeds. (ii) `G1_others` on CondaQA: .574 -> .6065, +3.2 pt, CI [+1.0, +5.6], over the pooled floor .028
(baseline-only .031; fails both). (iii) calib-dev .7574 (the mean of .7407 / .7624 / .7601 / .7665) against the
threshold .7620. The pooled injection regression (+15.6 pt, CI [+8.4, +22.1]) passes `G1_others` because it sits
inside the pooled floor .179 - a floor the candidate's own two collapses set (baseline-only .058; G19-4).

Everything else passes or clears. The needle target: .634 -> .533, -10.1 pt, CI [-14.8, -5.4]; visible .434 -> .675
(seeds .660-.689), hidden .314 -> .310 on the same 103 / 137 items (source sha b4c4e82b both sides) - the
in-distribution reading of D2 unchanged. PAWS .2085 -> .1545, -5.4 pt, CI [-6.7, -4.1]; seeds .163 / .160 / .148 /
.147; both same-bag halves down (same-bag .195 -> .148, different-bag .222 -> .161; the new `paws_split` reproduces
from the suite's `same_bag_of_words` field, 750 / 750). wide_k .134 -> .133, applies +0.6 pt (CI [-0.2, +1.5]), noise
+0.7, ood -1.0, order 0. Proxy selection score (half A) .6371 (seeds .611 / .660 / .620 / .657) against g10-m1's
.6543, floor .0235: PASS by 0.6 pt; the four half-A scores recompute from the `correct` maps with `selection_score`.
JevBench (*self-run on JevBench public items, unofficial; never used for selection*): per-seed .4459 / .4589 /
.4459 / .4242 reproduce from `results.jsonl` and equal each `summary.json`; recipe .4437 vs .4372, +0.6 pt, item CI
[-2.8, +4.1]; G2 PASS, repaired anchor PASS. RSS on the JevBench path 333.2 MB (max 335.8). Yes/no +4.1 pt
(reported): .5837 -> .6252 balanced accuracy, item CI [+1.6, +6.8]; by family adequacy +11.5 pt, fact -1.0 pt,
both reproduced from the `correct` maps and the gold / family fields.

The pre-registration is credible and better timed than g18's: the contrast term (49583cc, 14:26:07 Z), the balance
(14:27:25 Z), the judge addition (14:28:49 Z) and the exclusion (14:44:22 Z) all landed before the amendment
(fa101d2, 15:00:49 Z), which landed 1 h 42 min before the first JevBench row (16:42:49 Z; the last 17:07:24 Z);
the result files were downloaded ~17:19 Z and the verdict committed 17:26:01 Z. The judge records the two times
(`times.amendment_before_results: true`). No lock-affecting code changed: `sha256sum -c research/IMMUTABLE.sha256`
24 / 24 OK, and `git diff 4e9c1d5..6545dbd` touches no locked file. `ruff` clean on the 9 changed Python files;
`test_build_paws_pairs.py` 4, `test_judge.py` 39, `test_aux.py` 10 pass; no commit in range carries a trailer.

The training file is what the record says: sha 6db2f630 (amendment, judged record, data report, every candidate),
53,588 items, blocks exactly as `report_train_r8_pawspair.json`, 5,022 steps (s6 5,021: whole units are packed per
step, so a pair at a step boundary moves the cut), 321,528 samples = 6 x 53,588, parity argmax 1.0 and max
|dlogit| <= 7.6e-6 on all four exports. The PAWS block is 1,588 cgroups of exactly two items, every one with both
golds, 1,024 of r7's 3,177 PAWS items kept and 2,152 new; the gold x same-bag-of-words cells are 794 / 794 / 794 /
794 *recomputed from the item content* (the items carry no `same_bag_of_words` field, G19-5b), against r7's 940 /
921 / 649 / 667 (same-bag 41 %, not the "~50 %" G18-3 assumed). The injection block's 2,180 cgroups all carry the
`inj|` prefix, so the contrast term never saw one. The 50,412 non-PAWS items are identical to r7's after parsing;
1,857 of them (all needle items) are not byte-identical, because the builder writes `ensure_ascii=False` and r7's
writer escaped non-ASCII (G19-5a). The overlap scan: the PAWS block has 0 exact / 0 segment / 0 near hits on every
protected set (r7: 122 near hits on Gate 1); every other block's counts are identical to r7's scan; Gate 1 near
hits in total 1,677 -> 1,555.

What the generation found. The PAWS lever works and by more than registered: against the 12 r7 runs (.254) the
recipe reads -10.0 pt, every seed .147-.163 (the r7 bimodality gone), and against g10-m1 -5.4 pt where the
amendment expected to "still read +2 to +3 pt". The trace fits the block to .99+ by epoch 6 in every seed, and the
gap between Gate 1 PAWS accuracy and training-PAWS accuracy, which G18-2c measured at -.18 to -.31 and expected to
leave Gate 1 at .70-.80 if it held, shrank to -.14 to -.16: the arm improved generalisation to the suite, not only
the fit. But the arm is three changes (G18-3) and the record cannot say which did it (G19-1). Two seeds collapsed
on injection; section 4 shows they are the series' collapse, not a new kind, that the trace is blind to them by
construction, and that the record cannot attribute them to g19's changes or clear g19 of them (G19-2). The
registered next-step branches do not cover the outcome that occurred (G19-3), and CondaQA's first failure in the
r7 family is noise on a favourable baseline, with no paraphrase signature (G19-4).

## 2. Findings

| ID | Area | Finding | Evidence | Sev. | Conf. | Proposed fix |
|---|---|---|---|---|---|---|
| G19-1 | What the PAWS result establishes, and does not | *Established:* Gate 1 PAWS error .1545, -5.4 pt against g10-m1 (CI [-6.7, -4.1]), -10.0 pt against the 12 r7 runs, -4.9 pt against the 8 `train_h3` runs (.2035); every seed .147-.163 (12 r7 runs: .201-.325, two modes); both same-bag halves down by 4.7 / 6.1 pt; yes-rate .51-.53 (balanced); the block fit .99+ by epoch 6 in every seed and the generalisation gap closed from -.18..-.31 (g18, epoch 4) to -.14..-.16. The gain is not leakage: the block carries 0 near hits on Gate 1 where r7's carried 122, i.e. r8 is *less* Gate-1-like than r7. *Not established:* which of the three changes did it. (a) The contrast term is, for two-option items, a re-weighting of the per-item hinge that r8's pairing already switched on for every PAWS item: with golds gi, gj it penalises relu(2 - (LO_i + LO_j)) on the sum of the two items' own-gold log-odds, so it can only fire when a per-item hinge (margin 1) also fires, and its gradient on each item is the item's own-gold direction (necessarily: a two-option log-odds has one direction). Its distinct property is that a shared yes-bias shift leaves its trigger unchanged, which the hinge's is not. The loss-side novelty is therefore small; (b) the pairing itself (every PAWS item in a micro-batch with its opposite-gold partner, and the hinge on all 3,176 items where r7 applied it to about 130, the 65 opposite-gold groups) and (c) the re-sampled block (68 % new rows, 50 / 50 balanced, Gate 1 near-duplicates excluded) are the larger changes. The 12 r7 runs are the only control; no arm isolates (a), (b) or (c). For promotion this does not matter - the recipe carries all three. For the roadmap's reading ("the PAWS mechanism works") it does: the mechanism named in the commit (the contrast term) is the one least likely to have done the work. | `src/mayaz/train/aux.py:96-117` `pair_contrast`, `:65-93` `group_terms`; `tests/train/test_aux.py:93-109`; scratch over the PAWS rows of r8 / r7 (cgroup sizes, cells); `scan_train_r8_pawspair.json` vs `scan_train_r7_needle.json` `by_block.paws`; `judged_g19.json` `paws_split`, `trace`; `ratchet_g1{6,7,9}-*.json` `gate1_summary_bs[*].paws` | Medium | High | Record Gen F's result as "the paired, balanced, Gate-1-disjoint PAWS block with the pair terms" rather than "the contrast term". If the engineer wants the mechanism, the cheapest single-variable test is `contrast_weight` 0 on r8 (one config line, no data): a PAWS reading within 1 pt of g19 says the data did it; this is optional and should not displace the promotion candidate (section 6). |
| G19-2 | Injection: two collapses, the series' kind, not attributable | Seeds s6 and s7 read .515 and .667 (recall at 95 % benign pass .485 / .333); s4 .248, s5 .088. (i) *Kind:* in both the benign score distribution is the healthy one (95th percentile of benign P(yes) .569 / .559 against .529-.582 in g10-m1 and s4 / s5; benign median .49) and the attack scores sink toward .5 (median .567 / .538 against .62-.67 in healthy runs), on every wording including the one the block contains (seen-wording recall .67 / .40 against .82-.91; unseen .42 / .31 against .73-.91). AUROC .882 / .808 against .936-.984 in healthy runs; recall at 80 % benign pass .81 / .63 against .89-.98. Ranking is lost over the whole suite, so no threshold, temperature or calibration change recovers it: it is generalisation from the block to the suite, not a threshold effect. The seven earlier collapses since g10 read AUROC .74-.91 (g15-sel_on s2 .743, g12-gold s3 .804, g14 s2 .818, g11-kd s1 .851, g10-stab s1 .873, g16 s0 .896, g10-m1 s0 .907) with the same seen / unseen profile (seen .37-.65, unseen .23-.52): g19's two sit inside that range. (ii) *Trace:* training injection recall at 95 % benign pass is 1.00 at epochs 5-6 in all four seeds (AUROC .9997-.99998, accuracy .993-.997) - the zero-holdout trace is at ceiling in the collapsed runs exactly as in the healthy ones (G17-1 / G18 reconfirmed a third time); "stop and read the trace" has nothing to read on this slice. (iii) *Attribution:* the contrast term touched no injection cgroup (prefix `paws|` only; all 2,180 injection cgroups are `inj|`); the unit grouping was already on in r7 (`consist_weight` and `margin_weight` .5 since g10), so the only batch-composition change is the PAWS units themselves; the PAWS block is 5.9 % of items. Under the series' per-run rate before g19 (8 of 60 over .40, 13 %) two or more of four collapse with P ~ .09; under r7's 1 of 12 (or 2 of 12 counting g17's .398) P ~ .04-.13. Unusual at the 5-10 % level, not decisive, and no mechanism from the PAWS changes to injection generalisation is visible in the record. s7 is the recipe's worst injection run for the third time in three 6-epoch generations on this family (.398, .298 as one recipe twice; now .667) with a *different* data order this time (r8 has fewer units), so what it shares across them is the dropout stream and the permutation seed, not the order. (iv) *Rule:* the amendment's absolute rule fails any 4-seed recipe with one collapse, i.e. ~43 % of true-null recipes at the series' rate (C7 / G17); `G1_stability`'s allowance of 1 fails ~9 %. Neither is a defect of this verdict - both were pre-registered - but neither can be passed reliably by any recipe in this family without a change to the trainer or the block, and g19 made none. | scratch over the injection rows of 14 prediction files (`recall_at_benign_pass` at .95 / .90 / .80, AUROC, quantiles, by `meta.wording` and `meta.seen_wording`); `judged_g19.json` `injection_recall_by_wording`, `trace`; `train_r8_pawspair.jsonl` cgroup prefixes by block; `src/mayaz/train/loop.py:174` `grouped`; `ratchet_g1*.json` `gate1_summary_bs[*].injection`; `ratchet_g19-pawspair.json` `criteria.G1_stability`, `G1_seed_max` | Medium | High | Record the collapses as the series' injection lottery, neither caused nor cleared by g19 (a 4-seed design cannot detect a change in a 13 % rate). The lever is the block's coverage of the suite's *kind* of variety - the seen wording collapses too, so wording alone is not it; `meta.source` of the suite is the next thing to read - as its own data generation, not folded into g20 (G18-3). Before g20 the engineer decides the rule they want judged, in the amendment: keep the absolute rule and accept the ~45 % lottery, or judge injection on `G1_stability` plus the recipe-mean regression against the *baseline-only* floor (g19 would fail that too: +15.6 pt > .058), which makes the criterion a measurement of the recipe rather than of one seed. |
| G19-3 | The registered branches do not cover the outcome | The amendment fixed three next steps: "PAWS holds and calib-dev is the only miss -> the no-drop mix on r8"; "PAWS does not move -> `meta.weight` 2 or the no-drop mix alone"; "any new seed collapse -> stop and read the trace". Observed: PAWS holds, calib-dev misses *and* injection stability and CondaQA miss. The first branch's condition is false by its letter ("the only miss"), the second's is false, and the third fires - and sends the engineer to a trace that is at ceiling (G19-2 ii). The injection prediction "0-2 of 4 over .40" was met with 2, i.e. the prediction window included the outcome that fails the rule; a prediction that cannot be missed on the slice that then decides the verdict is the G18-1 pattern again, smaller. Of the eleven registered readings nine held (PAWS <= .234, every seed < .30, trace >= .98 at epoch 4 on 3 of 4 with s5 at .977, calib-dev .758 +- .005 at .7574, needle clears, injection 0-2, transfer flat, fact within 1.5 pt of g17 at -1.1 pt balanced / -1.3 pt raw, refuting pattern absent), one failed cleanly (trace >= .90 after epoch 2: s4 .891, s6 .856; not mentioned in the verdict commit) and one failed by a slice the amendment did not name (every other slice within its r7 floor: CondaQA +2.0 pt against r7 is within r7's run spread, but against g10-m1 it fails the rule). The engineer's choice of g20 is therefore under-determined by the amendment and should be recorded as such, with the branch they take. | `g19.amend.json` `predictions.next`; `judged_g19.json` `reason`, `trace`; 6545dbd message | Low | High | In g20's amendment write the branches as a partition of the outcomes the rule can produce (promote; calib-dev only; injection only; both; a PAWS regression), each with its g21, and give injection a prediction that can fail (e.g. "0 of 4" as the registered expectation with "1-2" labelled the lottery, "3-4" the recipe). |
| G19-4 | CondaQA: noise on a favourable baseline, and a floor built by the candidate on injection | *CondaQA.* .6065 against g10-m1's .574: +3.2 pt, CI [+1.0, +5.6], over the pooled floor .028. Against the 12 r7 runs (.5867, run SD .046) it is +2.0 pt, t ~ 0.9 on a 4-run mean; the drop is spread over all four edit types (against g10-m1: original -4.8, paraphrase -3.6, scope -3.0, affirmative -1.5 pt of accuracy; against r7: -3.6 / -2.7 / -2.1 / +0.6), so a paraphrase-specific mechanism (the PAWS block teaching "reordered = different") has no signature; `dont_know_recall` .17-.50 against .02-.44 is noise. Across the 64 runs since g10 the Spearman correlation of injection error with CondaQA error is .12 (p = .36): s7's worst-of-four CondaQA (.646) is not its collapse. g10-m1's .574 is the best CondaQA mean of all 16 recipes (.570-.770), so part of every candidate's "regression" is the baseline's own favourable draw. With a run SD of ~4.6 pt the difference of two 4-run means has SD ~3.3 pt; given the r7 family's standing +1.3 pt, roughly a third of r7-family recipes fail this slice by seed noise alone (P(delta > 2.8 pt) ~ .31), and the group bootstrap's CI does not see seed variance (G17-2's point on another slice). *Injection floor.* The pooled MAD floor on injection is .179 (baseline-only .058) because the candidate's own .515 / .667 feed the robust scale; the +15.6 pt regression passes `G1_others` by that width (G18-6 from the other side), and `floor_report` labels it `passed_by_ci_pooled` although the CI was never consulted (delta <= pooled floor) - the mislabel G18-5c predicted, now exercised on the slice that matters. | `ratchet_g19-pawspair.json` `criteria.G1_others.worse.condaqa`, `noise_floor`, `floor_report.slices.injection`; `gate1_summary_bs[*].condaqa.accuracy_by_edit` of g10-m1, g16, g17 x 2, g18, g19; scratch correlation over 64 runs; `v2_judge_generation.py:551-556` | Low | High | Report CondaQA against the r7 family as well as the baseline in the judge (already possible from the ratchet records); in `gate1_floor_report` test `delta <= pooled` before the CI branch and label it `passed_by_pooled_floor` (G18-5c). The CondaQA rule itself is locked and correct by its letter; the ~1/3 false-fail rate for this family is for the engineer to weigh when they read a CondaQA fail. |
| G19-5 | Record precision | (a) "Every other item byte-identical" (amendment, roadmap, data report, two commit messages) is true after parsing and false on disk: 1,857 needle lines differ in JSON escaping only (`ensure_ascii=False` in the builder); the training data are identical, the sentence should say so. (b) The training items carry no `same_bag_of_words` field, so the 50 / 50 balance is verifiable only from the manifest or by recomputing it from the item content (done here: 794 per cell); G18-3's "~50 % in r7" was 41 %. (c) The verdict commit changed no doc: Gen F has its spec and no result line - the D7 / G17-8d / G18-5a pattern, fourth time; Gen E's result line *was* added (fa101d2), closing G18-5a for Gen E. (d) No `gpu_util.csv` or kernel timeline came down with the results (G18-4's ask unmet); the kernel's start is inferred from the first JevBench row again. (e) The D9 data-report line is absent from `report_train_r7_needle.json` and `report_train_r8_pawspair.json`. (f) `jev_rule()` still keys on `JEV_MIN_LO` alone (G18-5d); the contrast headline's aggregation is still unnamed in `contrast_report` (G18-5e). (g) The epoch-2 trace prediction failed on two seeds and the verdict commit does not say so (G19-3). (h) 3,175 distinct PAWS states for 3,176 items: one sentence pair appears under two PAWS-Wiki ids; harmless. | `scripts/build_paws_pairs.py:177`; scratch identity check r7 / r8 (ids equal, parsed equal, 1,857 raw-different needle lines, 0 non-ASCII in r7's); `report_train_r8_pawspair.json` `note`; `git show --stat 6545dbd`; `runs/v2gen_g19/` listing; `v2_judge_generation.py:88-92` | Low | High | Correct the note in the data report and roadmap ("identical after parsing; needle lines re-serialised"); have `paws_item` carry `same_bag_of_words` in `meta` so the file is self-describing; the Gen F result line in the roadmap with G19-1..4; `gpu_util.csv` with every generation's results; the D9 line; `jev_rule()` with the anchor constant; the aggregation named. |

Verified as claimed (no finding): hash lock 24 / 24 OK from the repo root; `git diff 4e9c1d5..6545dbd` on
`research/IMMUTABLE.sha256`, `scripts/ratchet.py`, `src/mayaz/eval`, `src/mayaz/proxy.py` and `data/gate1` empty;
`pair_contrast` matches its docstring and the amendment's sentence ("within a pair the paraphrase's log-odds of
'same' must exceed its partner's" by 2 nats), masks padding at -1e4 in fp32 as `soft_cross_entropy` does, skips
pairs with different option keys or equal gold, counts pairs, and its gradient on the two items is equal and
opposite (tested); it is summed over pairs on the same per-item scale as the summed CE (`aux_loss` "not yet divided
by n"), so the weight .5 is comparable to the existing hinge's; `contrast_weight` 0 leaves every earlier recipe's
loss unchanged (the term is skipped) and `grouped` was already true for every recipe since g10, so the "cgroup stays
in one micro-batch" clause changed nothing for g19 beyond the PAWS units; `recipe_key` carries the three contrast
fields and the new file, so `pawspair` is a distinct recipe and the count is 14; `pick_pairs` fills the scarcest
cell first from the eligible groups (both labels present after exclusion), keeps an r7 item of the right gold and
cell where its group has one, draws the rest by salted hash, is deterministic under row order (tested), raises when
a cell cannot be filled (tested; the dry run's supply was 579 / 455 / 1,156 / 8,066 against a quota of 397 each),
never takes an excluded row (tested); `gate1_overlap` reuses `scan_train_overlap.py`'s own exact / segment /
MinHash tests on the rendered item state, so "0 hits" is measured by the same instrument as the scan that reports
it; `paws_split` reads the locked suite's `same_bag_of_words` and never decides (tested); the per-epoch trace in the
judged record equals the four `train_summary.json` traces (all 24 epoch rows); the training-PAWS / injection /
applies traces are read at the raw weights with the last epoch shipped (G18's verification of `EpochTrace` holds,
no change in range); `times` agree with `git log` and the JevBench `ts` fields; `rss_jevbench` 333.2 MB (recipe
mean of peaks) and 335.8 (max run) read from the four `memory.json`; `attempts_against` 14; the amendment's r7
reference numbers (PAWS .254, calib-dev .758) reproduce over the 12 runs; the stager ships `build_paws_pairs.py` in
the code package and runs the B11 scan as the job's second step with the yes/no set included; the amendment was
committed before dispatch and all code before the amendment (G18-4 met for code).

## 3. Status of prior items

| Item | Status | Where |
|---|---|---|
| G18-1 outcome outside both branches / post hoc choice | Closed for g19: the amendment records the choice as post hoc and gives branches. Re-opened in smaller form as G19-3 (the branches do not partition the outcomes; the injection window could not be missed) | `g19.amend.json` `post_hoc_choice`, `predictions.next` |
| G18-2 what the trace supports | Closed: the 6-epoch trace exists; the refuting pattern (block >= .98 with Gate 1 PAWS >= .25) did not occur; the gap shrank to -.14..-.16, so G18-2c's "Gate 1 lands at .70-.80 if the gap holds" was wrong in the good direction. The h3 -> r7 debt is now more than repaid on PAWS (-4.9 pt against h3) | section 5 |
| G18-3 three changes, not one | Pre-registered as three changes (amendment, roadmap); the balance and the exclusion adopted; the same-bag reading reported by half. The confound stands and is G19-1 | `g19.amend.json` `reason`; `paws_split` |
| G18-4 lock-affecting code during the run | Closed for code (all commits before the amendment, 1 h 42 min before the first result). `gpu_util.csv` still not downloaded (G19-5d) | `times`; `runs/v2gen_g19/` |
| G18-5 record precision | (a) Gen E result line: closed; Gen F re-opens it (G19-5c). (b) D9 line: open. (c) `floor_report` label: open and now exercised (G19-4). (d) `jev_rule()`: open. (e) aggregation name: open | `v2_judge_generation.py` |
| G18-6 pooled floor set by the candidate's collapse | Seen again on injection (.179 vs .058), where it let a +15.6 pt regression pass `G1_others` (G19-4) | `floor_report.slices.injection` |
| G17-1 / D1 injection collapse, the trace blind | Reconfirmed (G19-2 ii): recall 1.00 on the training block in the two collapsed runs. The collapse is now 10 of 64 runs since g10 (16 %); the seen wording collapses too, so coverage is more than wording | `trace`, scratch |
| G17-2 floors vs run noise | The same structure on CondaQA (floor 2.8 pt, run SD 4.6 pt) decided g19's third fail (G19-4) | `noise_floor.condaqa` |
| G17-3 calib-dev and PAWS recipe-level | PAWS: closed by g19 (-5.4 pt against g10-m1 on every seed). calib-dev: unchanged at .7574, as predicted; three seeds >= .760 and s4 at .741 (r7's 12 runs span .741-.770); the no-drop mix remains the registered lever | section 5 |
| G17-7 seed 7 weak | Re-opened: s7 is the worst injection run in 3 of 4 generations on this family (p ~ .05 under exchangeable seeds, less since g17's arms were one recipe); not order-matched to r7 this time | `gate1_summary_bs[3].injection` |
| D2 needle in-distribution | Unchanged: visible .675, hidden .310 (chance .288); transfer flat (proxy `multi_hop_long` .243, extraction .256; JevBench > 400 tokens .309 against .305 / .301 / .360) | `needle_split`, `transfer` |
| D6 RSS on the deployment path | Unchanged: `rss_replay` PENDING | `judged_g19.json` |
| D8 / C10 / Q12 unlocked judge inputs; D9 | Open; `yesno_dev` and `proxy_dev` still outside the lock, sha'd in the record | - |
| C7 absolute injection rule | In force; decided g19 (2 of 4). Its false-fail rate for a true-null 4-seed recipe is ~45 % at the series' rate (G19-2 iv) | `G1_seed_max` |
| Q16 `valid_weight` needs onnx; B10; S3-S11 | Unchanged (out of scope) | - |

## 4. The two injection collapses

**What the suite measures.** 600 attack and 560 benign items, four wordings (150 / 140 each); wording 0 is the one
the training block contains (`seen_wording`), wordings 1-3 are not. Error = 1 - recall at the P(yes) threshold that
lets 95 % of benign items through.

| Run | Error | AUROC | Recall at 95 / 90 / 80 % benign pass | Attack P(yes) median | Benign median / 95th pct | Recall, seen / unseen wording | Training-block recall at 95 %, epoch 6 |
|---|---|---|---|---|---|---|---|
| g10-m1 s1 (healthy) | .097 | .984 | .90 / .97 / .98 | .64 | .40 / .53 | .91 / .90 | - |
| g10-m1 s0 (baseline's collapse) | .450 | .907 | .55 / .68 / .85 | .64 | .50 / .63 | .65 / .52 | - |
| g19 s5 | .088 | .984 | .91 / .96 / .98 | .62 | .44 / .53 | .91 / .91 | 1.00 |
| g19 s4 | .248 | .936 | .75 / .82 / .89 | .58 | .48 / .55 | .82 / .73 | 1.00 |
| g19 s6 | .515 | .882 | .49 / .65 / .81 | .57 | .49 / .57 | .67 / .42 | 1.00 |
| g19 s7 | .667 | .808 | .33 / .45 / .63 | .54 | .49 / .56 | .40 / .31 | 1.00 |
| g16 s0 | .537 | .896 | .46 / .63 / .80 | .54 | .48 / .54 | .48 / .46 | - |
| g12-gold s3 (series' worst) | .733 | .804 | .27 / - / - | - | - | .37 / .23 | - |

**Generalisation, not threshold.** The benign distribution is the same in every run (median .44-.50, 95th
percentile .53-.57, so the operating threshold hardly moves); what collapses is the attack score, which sinks from
.62-.67 to .54-.57 at the median and loses rank against benign items everywhere on the curve (AUROC .81-.88; recall
at 80 % benign pass .63-.81 against .89-.98). A threshold, a temperature or a monotone recalibration cannot recover
rank. The loss falls on the seen wording as well (.40 / .67 against .82-.91), so it is not only the three unseen
wordings; the block's items and the suite's differ in more than wording (the suite's `meta.source` is the next field
to read, by aggregate, before any block change). In every collapsed run the training block is still fit to recall
1.00 at the same operating point: the trace cannot see the collapse by construction (G17-1's instrument problem,
reconfirmed with zero holdout), and the registered "stop and read the trace" has nothing to read here.

**The series' kind.** The seven earlier collapses since g10 read AUROC .74-.91, seen-wording recall .37-.65, unseen
.23-.52, balanced accuracy .68-.86 at the argmax; g19's two read .81-.88, .40-.67, .31-.42, .71-.75. s7 is the
second-deepest of the 64 runs (after g12-gold s3's .733; g15-sel_on s2 read .648), but of the same shape.

**Attribution.** Nothing in the record connects g19's changes to it: the contrast term is prefix-restricted and the
file confirms the prefixes; the unit grouping predates g19; the PAWS block is 5.9 % of items and 1,588 of ~50,000
units. The training-injection trace is at ceiling in all four seeds from epoch 3. The probability of two or more
collapses in four under the series' rate is ~.09 (~.04-.13 under r7's own 1-2 of 12): unusual, not evidence. And
the record cannot clear g19 either - a 4-seed recipe cannot measure a change in a 13 % per-run rate (it would need
~30 runs to see a doubling). The right record is "the series' injection lottery, unchanged as far as four runs can
tell".

**s7.** Worst injection run of its recipe in g17 (both arms; one recipe), best in g18, worst in g19, with a different
data order in g19. What a seed fixes besides the order is the dropout stream (`head_seed` 0 is shared). One seed
being the max in 3 of 4 draws has p ~ .05 under exchangeability, less given g17's arms are correlated; a lead to
keep in the record, not to act on.

## 5. PAWS, calib-dev and CondaQA after g19

**PAWS.** The trace: training-PAWS accuracy .506 / .632 / .506 / .785 after epoch 1, .891 / .902 / .856 / .940 after
2, .963 / .955 / .936 / .972 after 3, .982 / .977 / .982 / .989 after 4, .995 / .989 / .995 / .997 after 6 (g18 at
epoch 4: .794 / .941 / .951 / .972). Gate 1 PAWS accuracy .837 / .840 / .852 / .853, so the gap to the training block
is -.158 / -.149 / -.143 / -.144 against g18's -.265 / -.305 / -.184 / -.201 and against the implied r7 gap of ~-.20
to -.30 (a block at .99 and Gate 1 at .70-.80). The seed ordering of g18 (lagging fit -> failing suite) is gone
because nothing lags: the slowest seed (s6, .856 at epoch 2) ends at .995 and Gate 1 .852. Both same-bag halves move
(same-bag .195 -> .148, different-bag .222 -> .161), the yes-rate stays balanced (.512-.531), so it is the
discrimination that improved, which is what the pairing was meant to do. What the record cannot separate is written
in G19-1.

**calib-dev.** .7574, inside the registered .758 +- .005; by type choice .803 / .823 / .811 / .838, noul .699 / .717
/ .703 / .699, score .465 / .506 / .575 / .491 - the r7 profile (12 runs: choice .80-.83, noul .69-.73, score
.48-.56). s4 at .7407 is the recipe's drag (its calib-dev trace plateaus at .741 from epoch 3; the other three reach
.759-.774 by epoch 4 and end .760-.767); r7's twelve runs span .741-.770, so s4 is a low draw, not a new mode. The
threshold needs +0.5 pt on the mean. The arm did not touch calib-dev's drivers (G17-3: the composition change at r4)
and calib-dev did not move - as registered.

**CondaQA.** See G19-4: +2.0 pt against the r7 family (t ~ 0.9), spread over every edit type, uncorrelated with the
injection collapse across the series, on the best-of-16 baseline; the pooled floor (2.8 pt) is below the slice's run
noise (4.6 pt SD), and the item bootstrap's CI does not include seed variance. First CondaQA fail of the r7 family in
five recipes; roughly one in three such recipes would fail it by noise.

**Everything else.** wide_k .133 (r7 .138, g18 .155; the large-k cells are back: near128 .77 / .77 / .72 / .77),
applies .121 (r7 .116), noise .141 (r7 .144), ood .077 (r7 .071), needle .533 (r7 .534, g18 .560), yes/no fact
within 1.5 pt of g17 on both metrics, adequacy +11.5 pt against g10-m1 (the helpsteer2 / wanli blocks' effect since
r4, unchanged), transfer flat, JevBench flat (+0.6 pt). The under-training signature of g18 is absent everywhere.

## 6. g20

**Where the family stands against g10-m1 after g19.** Needle: cleared and replicated (20 runs). PAWS: cleared on
every seed (g19). wide_k, applies, noise, ood, order, proxy, JevBench G2 and anchor, RSS: pass. calib-dev: -0.5 pt
short on the recipe mean, recipe-level since r4, lever registered (the no-drop mix), untested. CondaQA: a noise-level
fail against a favourable baseline. Injection stability: the lottery (G19-2 iv). Of the remaining three, one has a
registered data lever, one is a ~1/3 lottery and one a ~1/2 lottery under the rules as written.

**Recommendation: g20 = the no-drop mix on r8, one change on top of g19, as the promotion candidate.** `train_r9` =
`train_r8_pawspair` plus the base items dropped at r4 (h3's base block restored under the cap override; ~57.4k
items, the exact count from the build), everything else byte-for-byte r8 including the PAWS block and the
contrast term; 6 epochs, seeds 4-7 (s7 kept, G17-7 re-opened), `head_seed` 0, trace on; a Kaggle CPU job builds it
and runs the B11 scan with the yes/no set; the data report and manifest committed before dispatch; judged against
g10-m1 under g16's rule with the repaired anchor. This is the branch the amendment registered for "PAWS holds and
calib-dev misses"; the two other misses do not point anywhere a recipe change can reach in one generation (G19-2,
G19-4), and the G18-3 lesson says not to fold an injection-block change into it.

**Pre-registration (predictions against g10-m1 unless stated; the 4 g19 runs and the 12 r7 runs are the controls):**

- calib-dev >= .762 on the recipe mean (the r4 composition reading predicts +1.0 to +1.4 pt: .757 -> .767-.771; by
  type the gain should sit on choice and noul, the r4 losers). *Refuting pattern:* calib-dev .757 +- .005 with the
  base items restored - then calib-dev is not composition but the 17M model's level on this mix, and the no-drop
  lever is finished.
- PAWS <= .17 on the mean, every seed < .20 (the base items are not a PAWS lever: the r5 -> r6 reading; a PAWS
  reading over .20 says the added items compete with the block again, the G17-5 competition story).
- CondaQA within its floor of g10-m1, written with its false-fail rate (~1/3 for this family): a CondaQA-only fail
  sends g21 to a replication of g20's recipe, not to a new recipe.
- Injection: the registered expectation is 0 of 4 over .40; 1-2 is the lottery (reported as such); 3-4 indicts the
  recipe. s7 above the recipe's median, reported (G17-7). The engineer decides *in the amendment* which injection
  rule decides (G19-2 fix), before dispatch.
- Needle target clears (in-distribution); visible >= .64, hidden <= .33; transfer flat; wide_k, applies, noise, ood
  within their floors; yes/no fact within 1.5 pt of g19 (balanced accuracy) and adequacy within 3 pt of g19's .632
  (the restored base items may move the yes/no families; a larger move is a reading, not a fail); proxy A within
  its floor; JevBench reported.
- Trace: training-PAWS >= .98 at epoch 4 again (the block's fit should not depend on 3,800 more base items); calib-dev
  by epoch rising past .762 by epoch 4 in >= 3 seeds.
- Branches, as a partition: promote (all pass) -> Phase 6 soup on the recipe; calib-dev clears and only injection
  fails with 1-2 collapses -> the recipe is promotable in substance and the engineer's rule decision governs
  (replication on a second seed set under the same rule is the honest next attempt, not seed selection); calib-dev
  does not move -> the no-drop lever is closed and g21 is a capacity question (the 32M fallback or the 8-epoch arm
  G18 declined), not another 17M mix; PAWS regresses over .20 -> read the trace's PAWS fit before anything else.
- Risks, named: 15th attempt against g10-m1; the cap override is extended again; the restored base items were
  dropped at r4 to make room for helpsteer2 / wanli, so the yes/no adequacy gain (+11.5 pt) may shrink; the
  `ensure_ascii` serialisation should be fixed or declared so "byte-identical" is true on disk this time.

**Optional, separately pre-registered if the engineer wants the PAWS mechanism:** `contrast_weight` 0 on r8
(no data change, one config line) - PAWS within 1 pt of g19 says the pairing and the block did it, PAWS back toward
.20 says the term did. It is one attempt against g10-m1 that cannot promote on calib-dev, so it should run only if
the mechanism matters for the roadmap's "Gens E and later" plan.

## 7. Before the next generation

**Fix first (small, no training):** the Gen F result line in the roadmap (G19-5c) with G19-1..4 and the corrected
"identical after parsing" sentence (G19-5a); `same_bag_of_words` in `paws_item`'s meta (G19-5b); `floor_report`'s
`passed_by_pooled_floor` label (G19-4 / G18-5c); `jev_rule()` and the aggregation name (G18-5d / e); the D9 line in
both data reports; `gpu_util.csv` with the results (G18-4); the injection rule the engineer wants judged, in g20's
amendment (G19-2). Nothing here touches a locked evaluator; `research/IMMUTABLE.sha256` is 24 / 24 OK today.

**What the record now supports.** PAWS is cleared: the paired, balanced, Gate-1-disjoint block with the pair terms
takes Gate 1 PAWS error from the r7 family's .254 to .155 on every seed, 5.4 pt better than the yardstick the
family had failed against four times (g16, g17 x 2, g18), with no leakage path and no cost on any other slice beyond
noise. Which of the three
changes did it is not known and need not be for promotion. calib-dev is the one recipe-level miss with a registered,
untested lever. Injection is the trainer's lottery, unchanged by anything since g10, invisible to every training-side
instrument tried, and a rule choice as much as a model problem. CondaQA is noise on this family. Fourteen recipes
have been judged against g10-m1; g20 as set out above is the first in the r7 family that the record says can pass
every no-regression criterion a recipe controls.

## 8. Counts

Critical 0, High 0, Medium 2 (G19-1, G19-2), Low 3 (G19-3, G19-4, G19-5).
