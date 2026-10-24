# Fable audit: V2 17M after g18 (the fatigue test)

Independent, read-only audit, 2026-10-24, of `fa82c9d..4e9c1d5` (5 commits, 15 files: the per-epoch training trace
that replaced the held-out probe, the G17-8 judge record fixes, the JevBench anchor repair in the locked
`scripts/ratchet.py` with its re-hashed line in `research/IMMUTABLE.sha256`, the g18 spec and amendment, the g18
verdict) on `v2-research`, against `doc/V2_17M_ROADMAP.md` rev. 2 and the earlier audits (`FABLE_AUDIT_G17.md`
G17-1..8, `FABLE_AUDIT_G16.md` D1-D10, `FABLE_AUDIT_GEN_C.md` C1-C11, `FABLE_AUDIT_GEN_B.md` B1-B12, Phase 0 / 1).
HEAD moved during the audit: two g19 preparation commits (c152f25, a5ac4b8: `scripts/build_paws_pairs.py`, its test,
the CPU-job stager) landed at 17:57 IST, and the job's two untracked outputs (`research/v2-17m/pawspair_manifest.json`,
`doc/runs/scan_train_r8_pawspair.json`) were downloaded at 18:09 IST; they are outside the audited range and are
read in G18-3 and section 6 only because they are the concrete form of the pre-registered next step. "Verified" = read at the cited line or produced by the
cited command on this box (`.venv`, `nice -n 15`, no GPU, no Kaggle, no downloads, no model inference; the 53.6k
training file was streamed once, PAWS rows only, for grouping aggregates; the 8 Gate 1 prediction files of g18 and
g10-m1 were read one at a time and reduced before the bootstrap; the yes/no, proxy and JevBench result files of
g10, g16, g17, g18 read locally). Aggregates only; no item text, per-item prediction or address appears here. The
sealed halves, the pressure set and calib-holdout were not opened.

Engineer decisions taken as given (2026-10-22): Arm 2 abandoned and the held-out probe dropped (G17 section 4); the
anchor repaired as specified in G17 section 5 after the diff was shown; g18 as one recipe `epochs4` on
`train_r7_needle` byte-identical, seeds 4-7, `head_seed` 0, epochs 6 -> 4 with lr and cosine schedule otherwise
unchanged, the per-epoch trace recorded only; judged against g10-m1 under g16's rule with the repaired anchor; the
predictions and the next step of `g18.amend.json`. And, after the verdict (2026-10-24): g19 is the paired PAWS block.

## 1. Verdict

**PASS.** The g18 verdict is correct and reproduces from the raw run files under the pre-registered rule: FAIL,
nothing promoted, 13th recipe against g10-m1. Every Gate 1 slice of all four runs matches the record to four
decimals (`G.summarize` on each prediction file; the four g10-m1 files likewise). PAWS error .471 / .364 / .233 /
.229, recipe .3243 against g10-m1's .2085: +11.6 pt, group-bootstrap CI [+10.2, +13.0] (recomputed with the locked
`recipe_bootstrap`: [+10.2, +13.1]) over the pooled floor .0517 (recomputed .0517); wide_k .1551 vs .1340, +2.1 pt,
CI [+0.1, +4.1] (recomputed [+0.0, +4.2]) over .0179 (exact); `G1_stability` FAIL because seed 4's PAWS error .471
exceeds .40 and the baseline recipe never collapsed on PAWS (allowed 0); calib-dev .7484 (the mean of the four
train summaries, .7475 / .7464 / .7468 / .7529) against the threshold .7620. The needle target clears on the
recipe's own seeds: .634 -> .560, -7.4 pt, CI [-11.8, -2.6] (recomputed [-11.2, -3.0]); visible .434 -> .604 (seeds
.573-.631), hidden .314 -> .316 on the same 103 / 137 items (needle source sha b4c4e82b on both sides). No seed
over .40 on injection (.040 / .360 / .133 / .072). Proxy selection score .6443 (the mean half-A score, .6429 /
.6486 / .6543 / .6314) against .6410: PASS by 0.3 pt. JevBench (*self-run on JevBench public items, unofficial;
never used for selection*): per-seed .4416 / .4286 / .4113 / .4199 reproduce from `results.jsonl` and equal each
`summary.json`'s accuracy; recipe .4253 vs .4372, -1.2 pt, item CI [-4.5, +2.3] - the locked `judge_jev` gives the
identical numbers (deterministic seed); G2 PASS; the repaired anchor PASS (delta > -3.0 pt, CI lower > -6.5 pt).
Under the former rule the anchor would have FAILed (lower bound -4.5 < -3.0); the overall verdict is FAIL either
way. RSS on the JevBench path: max VmHWM 335.6 MB (seeds 328.2 / 308.7 / 335.6 / 301.1). Yes/no +3.0 pt
(reported): the four `score_all` values match the score files, and the by-family deltas (adequacy +11.0 pt, fact
-2.5 pt, balanced accuracy) reproduce exactly from the `correct` maps.

The pre-registration is credible: the amendment was committed 2026-10-22 13:38:04 Z (c7607f0; the judge now records
it in UTC), the first JevBench row was written 2026-10-24 04:57:55 Z and the last 05:21:02 Z, the result files were
downloaded 12:02-12:03 Z and the verdict committed 12:06 Z. The anchor's *content* (`anchor_rule` version
`fable-g17-4`, -3.0 / -6.5) is in the amendment 39 hours before the first result; its *code* (f4c3351) landed at
04:38:32 Z, nineteen minutes before the first result and before the judge ran (G18-4). Hash lock 24 / 24 OK; the
`ratchet.py` line is re-hashed to 7112e150 and the other 23 entries are unchanged; the diff is the one specified in
G17 section 5 to the character (constant, comment, `judge_anchor` body, rule string, docstring, the three test
assertions). `ruff` clean on the 8 changed Python files; `test_ratchet.py` 10, `test_judge.py` 38,
`test_probe.py` 2, `test_v2_candidates.py` 7 pass; no commit in range carries a trailer. The run is byte-identical
to g16's training set: 53,589 items, 3,348 steps = 4 x floor(53,589 / 64), 214,356 samples = 4 x 53,589, training
sha 640d08a0 in every candidate and in the judged record; parity argmax 1.0 and max |dlogit| <= 6.3e-6 on all four
exports.

What the generation found is clear and is not what either pre-registered branch said. Fatigue is falsified in both
places it could show: cutting two epochs made PAWS 7 pt *worse* against the 12 r7 runs (.254 -> .324) and the
training-PAWS trace rises monotonically through the last epoch in all four seeds (.51-.55 after epoch 1, .79-.97
after epoch 4), with no peak and fall. But the "not fatigue" branch predicted PAWS *within its floor* of .254 and
visible needle .63-.65; observed .324 and .604. The outcome fell outside both branches (G18-1), and the trace reads
as the engineer says - the block is under-fit at 4 epochs and the seeds that fit it least fail Gate 1 PAWS most -
with two limits the record imposes on that reading (G18-2): it explains 4 vs 6 epochs *within* r7 and says nothing
about the debt the ratchet actually judges, r7 vs h3 at equal epochs (same 3,177 PAWS items, same six passes, 7 %
more steps); and Gate 1 PAWS accuracy sits 20-30 pt under training-PAWS accuracy in every seed, so a fully fit block
lands at r7's .20-.30, not at g10-m1's .204. The paired PAWS block (section 6) is a sensible next lever and is
confounded three ways as built (G18-3); its pre-registration should say so.

## 2. Findings

| ID | Area | Finding | Evidence | Sev. | Conf. | Proposed fix |
|---|---|---|---|---|---|---|
| G18-1 | The outcome fell outside both pre-registered branches | The amendment pre-registered two exhaustive-sounding branches read against the 12 r7 runs: *fatigue* (PAWS <= .234, calib-dev >= .758) and *not fatigue* (PAWS within its floor of .254, visible needle .63-.65, calib-dev 0.3-1.0 pt below .758). Observed: PAWS .324 (+7.0 pt; the floor is .052 pooled this time and .011-.012 in g17's ratchets, so "within its floor" fails under either), visible needle .604 (-7.3 pt against g17's .677, more than twice the predicted fall), calib-dev .7484 (-0.9 pt: the one not-fatigue number that held). Of nine pre-registered readings five held (needle target, transfer flat, calib-dev drop, no seed over .40 injection, the trace not "high and flat") and four failed (both PAWS branches, visible needle, seed 7). The next step was fixed as "if PAWS does not move, g19 is the paired PAWS block"; PAWS moved, in the wrong direction. The engineer's reading ("we were starving the model, not fatiguing it") and the choice of g19 are therefore post hoc with respect to the amendment - reasonable, supported by the trace (section 4), but not what was registered. | `g18.amend.json` `predictions`; `judged_g18.json` `needle_split`, `trace`; `ratchet_g18-epochs4.json` `criteria.G1_others.worse.paws`; the 12 r7 runs in `ratchet_g16-needle.json`, `ratchet_g17-*.json` | Medium | High | Record in the roadmap's Gen E result that the outcome was outside both branches and that g19 follows the trace reading, not the registered trigger. In g19's amendment, write the branches so that "worse" is a branch and name what each branch sends g20 to; a prediction set that cannot be missed is not a pre-registration. |
| G18-2 | What the trace supports, and what it cannot | *Supports:* under-training at 4 epochs, everywhere training matters. Against the 12 r7 runs at 6 epochs: PAWS +7.0 pt, wide_k +1.7 pt (the large-k cells: near128 .752 -> .713, near64 .803 -> .769, near32 .843 -> .806), needle +2.6 pt (t ~ 3; every filler length, the first-third depth .583 -> .517), calib-dev -0.9 pt (t ~ 3; noul -1.4, score -1.7, choice -0.6), yes/no fact -2.5 pt against g17 and g10-m1; the collapse / robustness slices (injection, noise, condaqa, ood) unchanged within their noise. The training-PAWS trace rises in every seed (.519 / .508 / .548 / .525 -> .565 / .685 / .727 / .737 -> .717 / .904 / .913 / .931 -> .794 / .941 / .951 / .972), injection and applies are fit by epoch 2-3 (.98-1.0), calib-dev plateaus at epoch 3 (.686 -> .736 -> .750 -> .748). The seed ordering is perfect (Spearman -1 of final training-PAWS accuracy against Gate 1 PAWS error) but n = 4 (a perfect ordering has two-sided p ~ .08): suggestive, not decisive. The PAWS errors stay symmetric (miss on gold-yes .495 / .356 / .231 / .212 vs false-yes on gold-no .448 / .372 / .235 / .247; yes-rate .48-.52; same-bag-of-words halves within 2-4 pt) - loss of discrimination, as in G17-5. *Cannot:* (a) "4 epochs" is both one third fewer steps and a compressed anneal - the lr fraction at the ends of epochs 1-4 is .90 / .54 / .16 / 0 against .96 / .80 / .54 / .28 / .07 / 0 over six, lr-weighted steps 1,675 vs 2,512 - and the PAWS learning starts in epoch 2; the trace cannot separate passes from high-lr steps. (b) The judged regression is r7 vs h3 at *equal* epochs (.254 vs .204): the same 3,177 PAWS items (`by_block` of both reports), six passes each, 5,022 vs 4,688 steps. Exposure is not lower in r7; "starving" explains the 4 -> 6 loss, not the h3 -> r7 debt, for which competition from the 3,600 added items (needle 2,500, helpsteer2 1,800, wanli 2,000; PAWS share per step 6.4 % -> 5.9 %) remains the live reading. (c) Gate 1 PAWS accuracy minus training-PAWS accuracy is -.27 / -.31 / -.18 / -.20 at epoch 4: if that gap holds at 6 epochs with the block at ~.99, Gate 1 lands at .70-.80 - exactly the two modes of the 12 r7 runs (.20-.21 and .26-.33). Fully fitting the block buys back the 4 -> 6 loss; closing to g10-m1 needs the gap to shrink or the competition to go. No 6-epoch trace exists; g19 at 6 epochs produces the first. | `runs/v2gen_g18/gen/cands/*/train_summary.json` `trace`; scratch over `gate1_summary_bs` of g16 / g17 / g18 and `calib_dev_by_type` of their `generation.json`; `data/mayaz_v2_17m/report_train_{h3,r7_needle}.json` `by_block`; `src/mayaz/train/loop.py` `_lr_lambda`; scratch over the 8 prediction files (PAWS rows) | Medium | High | Keep the engineer's reading as the working hypothesis for g19 with the two limits written into the amendment: the arm tests the within-r7 lever, the h3 -> r7 debt is unaddressed, and the pre-registered PAWS gain is modest (-2 to -4 pt against r7's .254, i.e. .21-.23, not g10-m1's .204). Pre-register the 6-epoch trace reading that would refute the lever: training-PAWS >= .98 from epoch 4 with Gate 1 PAWS still >= .25. |
| G18-3 | The paired PAWS block is three changes, not one | (Post-scope commits c152f25 / a5ac4b8, read only.) The amendment's next step says "meta.cgroup pairs so the margin and consistency terms act on the whole block; no new items". The builder *replaces* the block: it draws whole minimal pairs (one paraphrase, one non-paraphrase of the same sentence 1) from PAWS-Wiki labeled_final train at the pinned revision, keeps r7 items only where their sentence-1 group is eligible, and fills the rest by salted hash; the file's 3,177 PAWS items had 3,177 distinct states and only 122 sentence-1 groups with more than one member (65 opposite-gold), and the job's manifest confirms it: 1,487 of r7's 3,177 PAWS items survive (47 %), 1,689 rows are new (9,672 eligible sentence-1 groups of 30,675). The gold x same-bag-of-words balance that `paws_block` enforced on its sampled items (Gate 1 PAWS is 750 / 750 on it) is reported but not enforced, and the eligible subpopulation skews: 936 of 3,176 items (29 %) are same-bag-of-words (gold-yes 419, gold-no 517) against ~50 % in r7 and in the suite - the adversarial half of the task is under-represented by 2 to 1. The overlap scan is clean and unchanged against r7 (gate1 PAWS: exact 0, segment 0, near 126 vs 122; every other set identical to r7's scan within 1-4 near hits). And the mechanism: for two-option items the disagreeing-pair hinge is relu(1 - log-odds_i(gold)) + relu(1 - log-odds_j(gold)) - a per-item margin on each item's own gold log-odds with no cross-item term; the agreeing-pair KL never fires (pairs are opposite-gold by construction, cgroup sizes {2}). So the arm adds (i) a confidence-margin loss on every PAWS item (weight .5, margin 1 nat ~ p(gold) >= .73, zero on items already fit - the gradient concentrates on the lagging items the trace shows), (ii) minimal-pair batching (plan_epoch keeps a cgroup in one micro-batch), (iii) a different PAWS sample (the eligible-group subpopulation). It is a fair test of the engineer's starving reading - (i) is "more PAWS gradient where it is missing" - and a confounded test of "the minimal pair meets its partner", which is only (ii). It cannot promote on its own: calib-dev .758 against .762 is untouched by it. | `scripts/build_paws_pairs.py` `pick_pairs`, `rebuild`; `src/mayaz/train/aux.py:65-89` `group_terms`; `src/mayaz/train/data.py:141-149,96-122`; scratch over the PAWS rows of `train_r7_needle.jsonl` (3,051 cgroups, 2,929 singletons, 118 pairs, 4 triples; 3,177 distinct states, 1 distinct question); `data/gate1/manifest.json` (`paws_validation`) | Medium | High | Section 6: pre-register the arm as "PAWS margin loss + minimal-pair batching + re-sampled block (47 % of r7's items kept, same-bag-of-words 29 %)", with the predictions listed there; decide before dispatch whether the same-bag-of-words skew is accepted (it is a known confound against Gate 1's 50 / 50 suite) or the builder re-balances pairs by the cell of their gold-no row; 6 epochs; the 12 r7 runs are the control, no unpaired arm. If the arm moves PAWS, the cheap disambiguation later is a per-item margin flag on the r7 block (one loss line, no data change); if it does not, `meta.weight` 2 on PAWS items (read at `data.py:41`, zero code, no new items) is the plain upweighting test of the same reading. |
| G18-4 | Timing of the anchor code | The repaired anchor's rule and numbers were pre-registered in the amendment on 2026-10-22; the hash-locked code change landed 2026-10-24 04:38:32 Z, nineteen minutes before the first JevBench row (04:57:55 Z) and after the kernel had started (seed 4 trained 642 s before export and evaluation). The judge computed the ratchet locally with the new code (no kernel ratchet directory exists; the record carries the new rule string), so the verdict used the pre-registered rule. Unlike g17, no `gpu_util.csv` was downloaded for g18, so the kernel's GPU start is inferred, not read. | `git log --format=%cI f4c3351 c7607f0`; `runs/v2gen_g18/jevbench/*/results.jsonl` `ts`; `runs/v2gen_g18/` listing; `judged_g18.json` `times` | Low | High | Lock-affecting code changes land before dispatch, not during the run; download `gpu_util.csv` (or the kernel timeline) with every generation's results so the start time is on record. |
| G18-5 | Record precision | (a) The verdict commit changed no doc again: Gen E has its spec and no result line (D7 / G17-8d pattern, third time). (b) The D9 data-report line is still absent from `report_train_r7_needle.json` (G17-8e). (c) `floor_report`'s new third state `passed_by_ci_pooled` also labels a slice whose delta lies between the baseline-only and the pooled floor, which the ratchet passed by the pooled floor's *width* (the CI is never consulted when delta <= floor); not exercised in g18 (every slice is a bool), tested only for the delta-over-both-floors case. (d) `jev_rule()` keys the reuse of a kernel ratchet on `JEV_MIN_LO` alone; the branch is dead while `best.json` has four seeds, but a kernel ratchet made under the old anchor rule would be reused if a single-run best ever returned. (e) The yes/no contrast's headline (+3.0 pt) is `score_all`, the n-weighted mean of per-family balanced accuracies; an item-pooled balanced accuracy on the same files reads +3.8 pt (item CI [+1.6, +6.1]); the record labels the by-family metric (G17-8f, done) but not the headline's aggregation. | `git show --stat 4e9c1d5`; `v2_judge_generation.py:509-545,88-93`; `scripts/proxy_eval.py:73`, `src/mayaz/proxy.py:31-47`; scratch over `runs/v2gen_g18/yesno/*.json`, `runs/cpujob_yesno/yesno_scores/g10-m1-*.json`, `data/yesno_dev/*.jsonl` (gold and family only) | Low | High | The roadmap result line in the verdict commit (a checklist item); the D9 line; in `gate1_floor_report` test `delta <= pooled` before the CI branch and label it `passed_by_pooled_floor`; have `jev_rule()` include the anchor constant; name the aggregation in `contrast_report`. |
| G18-6 | The PAWS floor is set by the candidate's own collapse | The pooled MAD floor on PAWS was 1.1-1.2 pt in g17 and is 5.2 pt in g18: the candidate's four errors (.229 / .233 / .364 / .471) feed the robust scale, so one collapsed seed widened the recipe's own no-regression floor 4.7x (the baseline-only floor is 1.0 pt). Irrelevant here (+11.6 pt), but a +4 pt PAWS regression would have passed `G1_others` on this floor and failed on g17's; the same seeds also trip `G1_stability`, which is the rule that caught it. This is D4 / G17-2 seen from the other side: the pooled floor rewards instability on the regression test and punishes it on the stability test. | `ratchet_g18-epochs4.json` `noise_floor.paws`, `floor_report.slices.paws`; `src/mayaz/eval/gate1.py:231-252` (locked) | Low | High | Reported, not decided: G17-2's SD floor or the baseline-only floor next to the pooled one is in `floor_report` already; whether the deciding floor should be the baseline-only one is a rule change for the engineer (and would need the hash lock). |

Verified as claimed (no finding): `sha256sum -c research/IMMUTABLE.sha256` 24 / 24 OK from the repo root; `git diff
fa82c9d..HEAD` touches no locked file other than `scripts/ratchet.py` (the approved diff) and its line in the lock;
`src/mayaz/eval`, `src/mayaz/proxy.py`, the Gate 1 suites unchanged; the anchor test fails two runs at -3.5 pt and
passes two at exact parity, and a single run keeps the G2 rule string; under the repaired rule g16's and g17's
anchor criteria flip to PASS (-1.8 pt [-5.0, +1.3]; -1.6 pt [-5.2, +2.1]; 0.0 pt [-3.3, +3.3]) and their verdicts
stay FAIL on PAWS and calib-dev, as the commit says. The trace: `trace_blocks` takes every item of each block in
file order, holds nothing out and leaves the training list untouched (tested; `train_items` 53,589 in every
summary); `EpochTrace.__call__` only calls `predict` (no_grad, eval mode, mode restored, no random op) and
`evaluate`, never touches parameters, `finish` takes no model, the checkpoint is saved after `train` returns, so the
shipped weights are the last epoch's (tested: weights identical before and after two epochs of tracing, model left
in training mode); the trace refuses EMA and the `probe` key raises (tested); the traced blocks are rendered with
the training `rcfg` and no priors, as the training examples are (`la_tau` 0); accuracy is argmax against gold with
ties split; injection also carries recall at 95 % benign pass, balanced accuracy and AUROC; the cost is ~7.7k
forward passes an epoch, 0.19-0.23 s / step overall against g17's 0.18-0.21 with the probe. `trace_report` reads
exactly the per-epoch numbers of each `train_summary.json` (all 16 epoch rows checked). `record_times` writes both
times in UTC and compares them tz-aware; `failed_reason`'s anchor branch prints delta, CI and rule (tested; not
exercised, the anchor passed); `by_family_metric` labelled; `recipe_key` carries `train.epochs`, so `epochs4` is a
distinct recipe and the count is 13; `recipe_key` does not carry `trace`, correctly (the trace changes no weights).
The amendment's clauses all decided as written: `seed_max_error` .40 (s5 .36 passes), `targets` needle, `contrast`
reported only, `anchor_rule` recorded. Transfer flat: proxy `multi_hop_long` .255 (g17 .258 / .250, g14 .247),
extraction .256 (.254 / .250), JevBench > 400 tokens .305 (.360 / .301; 68 items). The G17-7 prediction failed
cleanly: seed 7's injection error .072 is below the four-seed median (.103); seed 5 is the weak run (.360, wordings
1-3 at .54 / .67 / .71 against .88 on wording 0 - G17-1's pattern once more). The training-injection trace is at
ceiling in every run (recall .99-1.0 from epoch 2) and uncorrelated with Gate 1 injection (Spearman -.21): the
zero-holdout version of G17-1. The r7 reference numbers in the amendment reproduce (12 runs: PAWS .2544, calib-dev
.7577). The post-scope builder: `test_build_paws_pairs.py` 3 pass, `ruff` clean, PAWS source pinned by repository
and revision, runs on a Kaggle CPU kernel with the overlap scan (gate1 suites including the PAWS validation suite,
proxy, both calib-devs, V1 test / eval, JevBench public, yesno_dev; exact, segment and MinHash) as its second step.

## 3. Status of prior items

| Item | Status | Where |
|---|---|---|
| G17-1 held-out probe measured nothing | Closed: probe and rollback removed, the `probe` key raises, the zero-holdout trace replaces it; reconfirmed - training injection at ceiling, uncorrelated with Gate 1 (-.21) | `src/mayaz/train/probe.py`, `run_v2_candidates.py` `EpochTrace`, `judged_g18.json` `trace` |
| G17-2 the two arms were one recipe | Roadmap records it. The SD floor next to the MAD floor was not added; the issue shows again from the other side (G18-6) | roadmap 214-216; `floor_report` |
| G17-3 calib-dev and PAWS are recipe-level | Closed: roadmap note revised to the 12-run numbers; the generation changed the schedule, not the seeds | roadmap 216 |
| G17-4 JevBench anchor fails at parity | Closed: repaired exactly as specified, hash re-locked after approval, tests; verdict content unchanged for g16 / g17; decided PASS on g18 where the old rule would have failed | `scripts/ratchet.py:37-39,118-130`, `IMMUTABLE.sha256:26`, `test_ratchet.py:103-121` |
| G17-5 fatigue not supported | Closed: tested and falsified in both the outcome (-2 epochs = +7 pt PAWS) and the trace (monotone rise, no fall). The "fit but not generalising" trace signature was not seen at 4 epochs and is untested at 6 (G18-2c) | section 4 |
| G17-6 D3 did not replicate | Closed in the roadmap. Fact at 4 epochs is -2.5 pt against g17 and g10-m1 (under-training, G18-2), not a block cost | roadmap 219; `contrast_diagnostics.by_family` |
| G17-7 seed 7 weak twice | Closed: s7 included, prediction pre-registered and failed; the data order is not a lead | `judged_g18.json` `gate1_summary_bs[3].injection` |
| G17-8 record precision | (a) anchor numbers in `reason`: closed (code, test). (b) one time zone: closed. (c) third `floor_report` state: closed with a labelling hole (G18-5c). (d) Gen D'' result line: closed; Gen E re-opens it (G18-5a). (e) D9 data-report line: open (G18-5b). (f) contrast metric label: closed | `v2_judge_generation.py:119-122,509-545,620-624,482` |
| D1 injection seed collapse | Open and unchanged: 0 of 4 over .40 (s5 .36); the series' rate stays ~14 % per run; the loss sits on wordings 1-3 again | `injection_recall_by_wording` |
| D2 needle in-distribution | Closed; the 4-epoch run says the needle reading also needs the training budget (+2.6 pt error, t ~ 3) | section 5 |
| D4 floors | Reported in the judge; G18-6 adds the pooled floor's dependence on the candidate's own collapse | `floor_report` |
| D5 anchor | Closed with G17-4 | - |
| D6 RSS on the deployment path | Unchanged: `rss_replay` PENDING, no replay since g14 | `judged_g18.json` `rss_replay` |
| D7 / B5 / Q11 roadmap fidelity | Re-opened for g18 (spec, no result) | roadmap 220-222 |
| D8 needle source, C10 / Q12 unlocked judge inputs | Open (sha'd, not locked); `yesno_dev` still untracked | - |
| D9 segment hits | Roadmap line only; data-report line still missing | - |
| C2 / C11 / R3 RSS, latency, memory at 1,536 | Unchanged (latency PENDING, no bench since P25) | `criteria.latency` |
| C7 absolute injection rule | In force; decided nothing (0 of 4 over .40) | `G1_seed_max` |
| Q16 `valid_weight` needs onnx | Open | `v2_judge_generation.py:61` |
| B9 amendment timing | Closed; the anchor code's timing is G18-4 | `times` |
| B10, S3-S11 | Unchanged (out of scope) | - |

## 4. The trace, the fatigue hypothesis and its alternatives

**What was measured.** After each of the four epochs, at the raw weights, accuracy on the training file's own PAWS
(3,177), injection (2,180; also recall at 95 % benign pass) and applies (1,000) items, and calib-dev (1,315;
overall and by type). Recorded only; the last epoch shipped (section 2, verified).

| Epoch | Training PAWS (s4 / s5 / s6 / s7) | Training injection acc | Training applies acc | calib-dev (mean; by type choice / noul / score) |
|---|---|---|---|---|
| 1 | .519 / .508 / .548 / .525 | .91-.96 | .81-.87 | .686 (.728 / .690 / .441) |
| 2 | .565 / .685 / .727 / .737 | .96-.99 | .95-.96 | .736 (.791 / .698 / .500) |
| 3 | .717 / .904 / .913 / .931 | .98-.99 | .98-.99 | .750 (.810 / .699 / .509) |
| 4 (shipped) | .794 / .941 / .951 / .972 | .99 | .99-1.0 | .748 (.807 / .698 / .513) |
| Gate 1, shipped | PAWS error .471 / .364 / .233 / .229 | injection error .040 / .360 / .133 / .072 | applies error .119 / .120 / .117 / .133 | - |

**Fatigue (overtraining over 6 epochs).** Falsified. The hypothesis predicted that fewer epochs help PAWS and that
the per-epoch reading peaks before the end; observed, PAWS worse by 7 pt with two epochs fewer, and a trace that
rises through the last epoch in every seed, fastest in epochs 2-3, with the lr already at .16 of peak at the end of
epoch 3. Nothing in the record now supports it and the record was built to see it.

**Under-training ("starving").** Supported for 4 vs 6 epochs, and not only on PAWS: section 5 shows every slice that
depends on fitting the training set moved the same way. On PAWS the trace adds two things the 12 r7 runs could not
give: the block is near chance after one pass and still 3-21 pt short after four, and the seeds that lag on the
block from epoch 2 (s4 .565, s5 .685 against .727 / .737) are the seeds that fail Gate 1 (.471, .364). With four
seeds the ordering is evidence of the right sign, not a measurement of the slope. The errors are symmetric and the
yes-rate is at .5 in every run (table in G18-2), so the under-fit shows as lost discrimination, as it did at 6
epochs - the same failure, deeper.

**What under-training cannot explain.** The ratchet judges r7 against h3 at six epochs each, where PAWS reads .254
against .204. Both files carry the same 3,177 PAWS items (`by_block` of `report_train_h3.json` and
`report_train_r7_needle.json`), each seen six times, and r7 runs 7 % *more* optimiser steps. If PAWS were starved
in r7 it is not starved of passes or steps; what changed is what runs between its passes - 3,600 added items, the
share per step down from 6.4 % to 5.9 % - which is G17-5's competition reading and is untouched by g18. The two
readings are not rivals: epochs set the fit *within* a mix; the mix sets the level at a given fit. g19's lever
(more PAWS gradient) acts on the first and hopes to reach the second.

**Fit but not generalising.** The amendment's trace signature - high and flat while Gate 1 stays .25-.27 - was not
seen, because the block was not fit at 4 epochs. The gap it was meant to measure is visible anyway: Gate 1 PAWS
accuracy is .20-.31 under training-PAWS accuracy in every seed. Gate 1 PAWS (PAWS-Wiki *validation*, 750 / 750 on
gold and same-bag-of-words) is the same task as the block, so a block at .99 with that gap gives Gate 1 .70-.80 -
the r7 modes. The 6-epoch trace g19 will produce is the first direct reading of whether the gap closes as the
block is fit; G18-2 pre-registers the refuting pattern.

**Seeds.** The 4-epoch run is bimodal like every KD-mix run since g14 (.229 / .233 against .364 / .471), and the
trace puts the fork at epoch 2. A per-item margin that is zero on fit items and positive on lagging ones is the
kind of term that should pull the lagging seeds up first; whether it removes the mode is g19's cleanest
pre-registrable prediction (section 6).

## 5. Four epochs against six, every slice

g18's four runs against the twelve r7 runs at six epochs (g16, g17 x 2), recipe means; t from the seed spreads.

| Slice | r7, 6 epochs (12 runs, SD) | g18, 4 epochs (4 runs, SD) | 4 - 6 | Reading |
|---|---|---|---|---|
| PAWS error | .2546 (.045) | .3243 (.116) | +7.0 pt (t ~ 1.2) | under-fit block, deeper bimodality |
| wide_k error | .1381 (.016) | .1551 (.027) | +1.7 pt | large-k cells: near128 .752 -> .713, near64 .803 -> .769, near32 .843 -> .806; k = 2-8 unchanged |
| needle error | .5344 (.021) | .5604 (.012) | +2.6 pt (t ~ 3.1) | every filler length (600: .577 -> .547; 1200: .469 -> .447; 2400: .351 -> .325), first-third depth .583 -> .517 |
| applies error | .1162 (.007) | .1225 (.007) | +0.6 pt (t ~ 1.5) | marginal |
| ood error | .0705 (.012) | .0725 (.008) | +0.2 pt | flat |
| noise flip rate | .1443 (.009) | .1376 (.005) | -0.7 pt (t ~ -1.8) | flat to slightly better |
| condaqa error | .5867 (.046) | .5699 (.051) | -1.7 pt (t ~ -0.6) | noise |
| injection error | .1764 (.153) | .1512 (.145) | -2.5 pt (t ~ -0.3) | noise (per-run SD 15 pt) |
| calib-dev acc | .7577 (.0076) | .7484 (.0030) | -0.9 pt (t ~ 3.4) | choice -0.6, noul -1.4, score -1.7 |
| calib-dev ECE | .131 | .128 | - | flat |
| yes/no fact (bal. acc) | g17 .630 | .605 | -2.5 pt | BoolQ needs the budget too (G17-6 stands: this is epochs, not the block) |
| yes/no adequacy | g17 .615 | .626 | +1.1 pt | flat |
| JevBench (unofficial) | g17 .421 / .437 | .425 | - | flat |

The within-run calib-dev trace agrees: epoch 3 -> 4 is flat (3 of 4 seeds down <= 1.2 pt, one up 0.6) while the
block-fit traces still rise, i.e. the last epoch at near-zero lr buys the training blocks and not the dev set; the
6-epoch runs end 0.9 pt higher, so the dev gain comes from the extra high-lr epochs, not from the anneal. "Epochs
back to 6" is settled by this table; a schedule arm other than 6 epochs (e.g. 8) is not worth an attempt against
g10-m1 while the PAWS and calib-dev debts are recipe-level - it would at best shave the under-fit on slices that
are already within their floors.

## 6. g19: the paired PAWS block

*The builder is in c152f25 / a5ac4b8, after the audited range; read, tested (3 pass). The Kaggle CPU job has run;
its manifest and overlap scan are untracked in the working tree. Nothing below has been pre-registered yet.*

**What it built.** `train_r8_pawspair`: r7 with its PAWS block replaced by 1,588 minimal pairs (3,176 items, one
fewer than r7; 53,588 in all) from PAWS-Wiki labeled_final train at the pinned revision - per sentence 1, one
paraphrase and one non-paraphrase, each pair one cgroup (1,588 cgroups of size 2, every one with both golds) - r7
items kept where their group is eligible (1,487 kept, 1,689 new; 9,672 eligible groups of 30,675), the rest drawn
by salted hash; smoothed gold targets, no teacher; yes-rate .500; every other item byte-identical. Same-bag-of-words
share 29 % (gold-yes 419 / 1,588, gold-no 517 / 1,588) against ~50 % in r7's sampled block and 50 % in the Gate 1
suite. Overlap scan: gate1 PAWS exact 0, segment 0, near 126 (r7: 122); all other protected sets identical to
r7's scan within 1-4 near hits; JevBench public 0 / 0 / 2 as before. Deterministic (tested), aggregates only.

**What the loss then does** (`group_terms`, two options, opposite gold): for each pair, relu(1 - log-odds_i(gold)) +
relu(1 - log-odds_j(gold)) x `margin_weight` .5. No cross-item term; the partner only fixes which items share a
micro-batch. The KL term is inert (no agreeing pairs). So "the margin acts on the whole block" is true and means: a
per-item confidence margin on every PAWS item, zero once p(gold) >= .73, so the gradient goes to the items the
trace shows lagging. That is the engineer's starving reading implemented as a loss; it is not a contrastive
pairing. The data change on top (eligible-group rows; same-bag-of-words no longer balanced) is a third variable.

**Why run it anyway.** It is cheap (existing loss, one CPU build), it is the only lever that targets the block's fit
without changing epochs, the 12 r7 runs are its control, and if it moves PAWS the three variables can be
separated afterwards at one attempt (a per-item margin flag on the r7 block, one loss line) or not at all if the
engineer only needs the gain. If it does not move PAWS at 6 epochs with the block at ~.99 in the trace, the starving
reading is finished and the mix is the remaining lever.

**What it cannot do.** Promote. calib-dev is .758 against .762 on r7 and the arm does not touch calib-dev's
drivers (G17-3: the composition change at r4). A g19 that fixes PAWS fails calib-dev by the rule. Either the
engineer accepts a mechanism generation (14th attempt), or adds the no-drop mix (G17 fix 5, ~57.4k items under the
cap override) as a second arm (15th) - *not* folded into the paired arm, which would confound the PAWS test.

**Pre-registration for the paired arm (6 epochs, seeds 4-7, `head_seed` 0, trace on, g16's rule with the repaired
anchor, against g10-m1; read against the 12 r7 runs where stated):**

- Build facts, now known and to be recorded in the amendment rather than predicted: 47 % of r7's PAWS items kept,
  same-bag-of-words 29 % (a 2 : 1 under-representation of the adversarial half the suite balances at 50 %), scan
  clean. The engineer decides before dispatch whether to accept the skew as a named confound or to re-balance the
  pairs by the cell of their gold-no row; either way the pre-registered PAWS reading should be given by
  same-bag-of-words half (the ratchet's `paws_like` does not split it; the judge can report it).
- PAWS: recipe error <= .234 (-2 pt or more against .254); every seed < .30 (the bimodality gone). Both hold -> the
  lever works and the mode was the under-fit; mean holds and a seed stays over .30 -> the lever works on the fit
  and not on the instability; neither -> starving is finished (see the trace clause). Against g10-m1 the slice will
  still read +2 to +3 pt and may still fail `G1_others` on a tight floor; say so in advance.
- Trace: training-PAWS >= .90 after epoch 2 and >= .98 after epoch 4 (faster fit than g18's .57-.74 / .79-.97);
  the refuting pattern is >= .98 from epoch 4 with Gate 1 PAWS >= .25.
- Everything else within its floor of the 12 r7 runs: calib-dev .758 +- .005 (a move of 1 pt either way means the
  margin interacts with the rest of the file), wide_k, applies, noise, ood, condaqa; needle target clears
  (in-distribution); injection 0-2 of 4 over .40; transfer flat; yes/no fact within 1.5 pt of g17.
- Branches that send g20 somewhere: PAWS holds and calib-dev is the only miss -> the no-drop mix on r8; PAWS does
  not hold -> `meta.weight` 2 on the r7 PAWS block (no code, no new items; tests the gradient share without the
  pairs and the re-sample) or the no-drop mix alone; a new instability (a seed over .40 on PAWS or injection) ->
  stop and read the trace before another attempt.
- Risks, named: the block is half new rows (the roadmap must call it a re-sampled block, not r7's block paired);
  the same-bag-of-words skew; the unit-based shuffle plan changes every step's composition, so no seed is
  order-matched to r7 (already true across generations); the two job outputs are untracked and should be
  committed with the r8 data report before dispatch (B12: the training sha travels into the record); 14th attempt
  against g10-m1.

## 7. Before the next generation

**Fix first (small, no training):** the Gen E result line in the roadmap with G18-1 / G18-2 (and the rule that the
verdict commit carries it); the D9 data-report line; `floor_report`'s label for a delta passed by the pooled floor's
width; `jev_rule()` to include the anchor constant; the headline aggregation named in `contrast_report`; lock-
affecting code changes land before dispatch and the kernel's `gpu_util.csv` comes down with the results (G18-4).

**What the record now supports.** Fatigue is closed. Four epochs is closed (section 5). The needle target is beaten,
replicated, in-distribution and sensitive to the training budget like everything else. The no-regression side is
where every r7 attempt dies: PAWS is a fit-and-generalisation debt of which the within-mix part can be worked
(g19) and the cross-mix part (h3 -> r7, competition) is untouched; calib-dev is a composition debt (r4) that only
the mix can repay. The anchor rule is repaired and decided correctly. Thirteen recipes have been judged against
g10-m1; the next one should be the first in six that can pass both no-regression criteria at once, or it should be
declared a mechanism test in its amendment.

**g19, as the engineer has set it, with the pre-registration of section 6**: one arm `pawspair` (or two, with the
no-drop mix on r8 as the promotion candidate), 6 epochs, seeds 4-7, trace on, judged against g10-m1 under g16's
rule with the repaired anchor. Nothing touches a locked evaluator; `research/IMMUTABLE.sha256` is 24 / 24 OK today.

## 8. Counts

Critical 0, High 0, Medium 3 (G18-1, G18-2, G18-3), Low 3 (G18-4, G18-5, G18-6).
