# Fable audit: V2 17M after g17 (the stability generation)

Independent, read-only audit, 2026-10-22, of `11b1b6e..HEAD` (5 commits, 16 files: the injection probe and
rollback rule, the judge fixes D4 / D6 / D8 / D10, the recipe-key change, the g17 spec and amendment, the g17
verdict) on `v2-research`, against `doc/V2_17M_ROADMAP.md` rev. 2 and the earlier audits (`FABLE_AUDIT_G16.md`
D1-D10, `FABLE_AUDIT_GEN_C.md` C1-C11, `FABLE_AUDIT_GEN_B.md` B1-B12, `FABLE_AUDIT_PHASE_1.md` S1-S12,
`FABLE_AUDIT_PHASE_0.md` Q1-Q18, P25). HEAD was 60cf7d0 throughout. "Verified" = read at the cited line or produced
by the cited command on this box (`.venv`, nice'd, no GPU, no Kaggle, no downloads, no model inference; the 53.6k
training file was streamed once for group / block / target aggregates and once for the probe split; the 12 Gate 1
prediction files of g17 and g10-m1 were read one at a time, the PAWS rows of g14 and g16 once more; the yes/no,
proxy and JevBench result files of g10-g17 read locally; the tokeniser ran on the 240 needle-suite items only).
Aggregates only; no item text, per-item prediction or address appears here. The sealed halves, the pressure set
and calib-holdout were not opened.

Engineer decisions taken as given (2026-10-22): g17 as two recipes on `train_r7_needle` byte-identical, seeds 4-7,
`head_seed` 0, both holding out 10 % of the injection block's groups as a per-epoch probe, `probe_ckpt` with the
rollback rule; the promotion rule of `g17.amend.json` (g16's rule unchanged, the replicate must clear the needle
target on its own seeds); g10-m1 stays the yardstick; and, after the verdict, **Arm 2 (the checkpoint rollback
rule) is abandoned**, the stated reason being that holding out the probe data did more harm than good (section 4
tests the reason). Three focus items were added to the brief: the Arm 2 decision (section 4), the JevBench anchor's
operating characteristics and a repaired rule (section 5), the PAWS regressions and the "training fatigue"
hypothesis (section 6).

## 1. Verdict

**PASS.** The g17 verdict is correct and reproduces from the raw run files under the pre-registered rule: FAIL for
both recipes, nothing promoted. The needle target clears on the replicate's own seeds - error .634 -> .532, delta
-10.2 pt, group-bootstrap CI [-14.4, -6.0] (recomputed from the 2 x 4 prediction files with the locked
`recipe_bootstrap`: [-14.8, -5.7]; `probe_ckpt` .525, [-15.8, -6.5] / recomputed [-15.6, -6.3]); the per-seed
needle errors .538 / .533 / .513 / .546 and .500 / .538 / .525 / .538 match the record exactly, as does every
other Gate 1 slice of all eight runs (`G.summarize` on each file). The visible / hidden split reproduces on the
same 103 / 137 items (needle-source sha b4c4e82b recorded for recipe and baseline): visible .434 -> .677 / .680
(seeds .660-.709; prediction >= .60 met), hidden .314 -> .310 / .321 (prediction <= .33 met; chance .288). No seed
exceeds .40 on injection (replicate .103 / .115 / .160 / .398, `probe_ckpt` .085 / .108 / .082 / .298). The three
fails are as recorded: PAWS +4.5 / +6.3 pt (CI [+3.4, +5.7] / [+5.1, +7.7]; recomputed [+3.3, +5.8] / [+5.0,
+7.7]) against floors of 1.2 / 1.1 pt; calib-dev .7609 / .7556 against the threshold .7620; the JevBench anchor
(replicate -1.6 pt, CI [-5.2, +2.1]; `probe_ckpt` 0.0 pt, CI [-3.2, +3.2], recomputed [-3.0, +3.3]). RSS on the
JevBench path 332.5 / 333.7 MB (the max of each recipe's four `memory.json` peaks). Yes/no +3.9 / +4.0 pt,
reported only. `recipes_judged_against_incumbent` 12.

The pre-registration is credible: the amendment and spec were written 16:15:14 and committed 16:15:40 IST
(10:45:40 Z, f69a621), the kernel's GPU first busy at 10:58:03 Z (`runs/v2gen_g17/gpu_util.csv`), the first
JevBench row at 11:18:14 Z (replicate-s4) and the last at 12:21:58 Z (replicate-s7); the train summaries landed
18:00-18:04 IST, the judged record 18:17:49, the verdict commit 18:18:35. The judge now records both times itself
(`times.amendment_before_results: true`), which closes B9. Hash lock 24/24 OK, locked evaluators and
`IMMUTABLE.sha256` unchanged in scope, `ruff` clean on the 9 changed scripts, modules and tests, the touched
tests pass (`test_probe.py` 7, `test_judge.py` 34, `test_v2_candidates.py` 7, the new `test_on_epoch` of
`test_loop.py` 1; the whole of `test_loop.py` could not be run on this box - the interpreter aborted while loading
torch's extension modules at ~130 MB free RAM, which is the box, not the test), no commit carries a trailer. The
probe split re-derives from the training file to the byte (113 of 1,129 groups, groups sha 6f7941c8, 218 probe
items with 98 positives, 99 / 4 / 218 / 8 base / noise / injection / needle items excluded, 53,260 training items,
4,992 steps = 6 x 53,260 / 64, 319,560 samples = g16's 321,534 - 6 x 329). `predict` restores the model's mode
(`evaluate.py:18,30`), so the per-epoch probe did not switch dropout off for the following epochs.

Two findings are High and both are about what the generation measured rather than its verdict. The per-epoch probe
measured nothing: on 98 positives and 120 benign items its recall took seven values (88-94 of 98) across all 48
epoch readings of all eight runs, the rollback rule could not fire (the largest within-run drop was 3 pt against a
10 pt trigger), and the probe's last / lowest / mean recall is uncorrelated with the Gate 1 injection error of the
same run (G17-1). And because the rule never fired, the two arms are one recipe trained twice: same data, same
split, same seeds; the agreement of their Gate 1 choices at the same seed (.81-.83) is the agreement of different
seeds (.79-.83), so every arm-to-arm difference in the record - PAWS +1.8 pt, calib-dev -0.5, injection -5.1,
JevBench +1.6 - is run-to-run noise with the data held fixed, and it says the PAWS floor (1.1-1.2 pt) is about a
third of the real run noise on that slice (G17-2). What g17 does establish, with 8 new runs on g16's data (12 in
all), is that the r7 recipe's misses are recipe-level, not seed wobbles: calib-dev .7577 over 12 runs against
g14's .7626 and the .7620 threshold, PAWS .254 against g10-m1's .209 and g14's .238 (G17-3). The needle target is
cleared, replicated and in-distribution; the no-regression side cannot be passed by this data recipe at any seed.

## 2. Findings

| ID | Area | Finding | Evidence | Sev. | Conf. | Proposed fix |
|---|---|---|---|---|---|---|
| G17-1 | The probe measured nothing | The probe is at ceiling and blind to what Gate 1 measures. Ceiling: 98 positives, so recall moves in 1.02 pt steps; the benign threshold is set by 6 of 120 benign items; across all 48 epoch readings recall took the values 88-94 of 98 (.898-.959), balanced accuracy .84-.97, AUROC .95-.99. The rollback trigger (a fall of more than 10 pt from the best epoch) needed a loss of 10 items; the largest within-run fall was 3 items (`probe_ckpt`-s4, .959 at epoch 2 -> .929 at epoch 6), so the rule could not fire and did not. Blind: across the 8 runs the Spearman correlation of the probe's last-epoch recall with the run's Gate 1 injection error is +.23, of its minimum +.05, of its mean +.48 (the wrong sign), of its balanced accuracy +.08; the gap between probe recall and Gate 1 recall is .01-.10 on six runs and .35 / .21 on the two s7 runs. Why: the probe is a 10 % slice of the block it is scored on - same templates, no wording field (the block carries none; the Gate 1 suite has four wordings) - so it reads how well the block was fit, and the block is fit by epoch 1. The weak runs lose Gate 1 on wordings 1-3 (replicate-s7 recall by wording .91 / .59 / .37 / .63; healthy runs .93-.95 / .88-.95 / .67-.92 / .87-.92); in all 8 runs over .40 since g10 the loss sits on wordings 1-3 (wording 0 .46-.83), wording 2 the deepest in 5 of them. The "basin vs excursion" question D1 asked is therefore unanswered - the probe cannot see a basin or an excursion on the Gate 1 slice - and the amendment's stop rule holds in substance though not by its letter (s7 read .398, not > .40): the Gate 1 slice measures wordings the block does not contain, and the remedy is data. | `runs/v2gen_g17/gen/cands/*/train_summary.json` `probe.trace`; `src/mayaz/train/probe.py:44-55`; `src/mayaz/eval/gate1.py:51-58`; `judged_g17.json` `injection_recall_by_wording`; `doc/runs/ratchet_g1*.json` `gate1_summary_bs[*].injection.recall_by_wording`; scratch correlations over the 8 runs | High | High | Drop the held-out probe (section 4). If a training-side injection signal is wanted it must contain the Gate 1 wordings' *kind* of variety without the Gate 1 items - i.e. the block needs wording variety first, and the signal is then a by-product; a checkpoint rule on an in-pool slice is not a remedy for an out-of-pool failure. |
| G17-2 | The two arms are one recipe | With the rule never firing, `replicate` and `probe_ckpt` differ only by GPU non-determinism (fp16, no deterministic flags; the data order and dropout stream are the seed's). Same-seed agreement of Gate 1 choices between the arms is .831 / .810 / .831 / .835; between different seeds of one arm .789-.813; between g10-m1's seeds .816-.829. Consequences: (a) the generation spent two attempts against g10-m1 (now 12) on one recipe; (b) every arm-level difference is pure run noise at fixed data: PAWS .2535 vs .2717 (+1.8 pt), calib-dev .7609 vs .7556, injection .194 vs .143, JevBench .421 vs .437, condaqa +2.0; (c) the `probe_ckpt` prediction "every other slice within its floor of the replicate" was falsified by that noise alone (PAWS +1.8 pt against a 1.1-1.2 pt floor); (d) the pooled MAD floor on PAWS (1.1-1.2 pt) is about a third of the slice's run-to-run spread - the per-run SD of PAWS error is 3.9 pt over the 8 g17 runs, 5.8 over g16's, 4.8 over g14's, against 1.8 on g10-m1 - because the MAD is built to discard the far seed (R15), and on PAWS the far seed is not an outlier but one of two modes (.20-.21 in 5 of 12 r7 runs, .26-.33 in 7). On the positive side, eight runs on g16's data make the r7 recipe the best-measured recipe of the series (12 runs) and that is what G17-3 reads. | scratch agreement over `runs/v2gen_g17/gate1/*/preds_*.jsonl` and `runs/v2gen_g10/gate1/*`; `ratchet_g17-*.json` `noise_floor.paws`, `gate1_summary_bs`; `src/mayaz/eval/gate1.py:231-252` (locked) | High | High | Record in the roadmap that g17's arms are one recipe (the attempt count is 12 by the letter of the rule; the generation was one recipe twice). For floors on bimodal slices the judge can report, next to the MAD floor, the plain SD floor `sd x sqrt(1/S_a + 1/S_b)` from the same seeds (reported, not deciding) so the engineer sees when the two disagree by 3x. |
| G17-3 | calib-dev and PAWS are recipe-level | D4 read the g16 misses as "mix drift plus one seed each". With 12 runs on `train_r7_needle` that reading is revised: calib-dev .7566 (g16) / .7583 (g17; 8 runs, SD .0054) = .7577 over 12 runs against g14's .7626 (SD .0016) and g10-m1's .7720 - -0.5 pt vs g14 (t ~ 1.9), -1.4 pt vs g10-m1 (t ~ 4); the locked floor is max(.01, ...) = .01, so the threshold is .762 and the recipe sits 0.4 pt under it on average. PAWS error .2544 over the 12 r7 runs vs .2357 over the 12 `train_r6_kd` runs (g14, g15 x 2; +1.9 pt, t ~ 1.0 - not resolvable) vs .2035 over the 8 `train_h3` runs (g10-m1, g10-stab; r6 - h3 = +3.2 pt, t ~ 2.0; r7 - h3 = +5.1 pt, t ~ 3.4). Both debts arrived with the g14 mix line (calib-dev at r4, section 6), the needle block adds at most ~2 pt PAWS and ~0.5 pt calib-dev and neither addition is significant. The needle target is cleared on 12 of 12 runs (.500-.583; recipe .534 vs .634) and is in-distribution (D2; transfer flat again: proxy `multi_hop_long` .258 / .250 vs g14 .247, extraction .254 / .250 vs .254, JevBench > 400 tokens .360 / .301 vs .349 - 68 items, seed SD ~5 pt). So another seed set of r7 is an attempt spent for nothing: the recipe cannot pass calib-dev or PAWS as it stands. | `runs/v2gen_g1{4,6,7}/gen/generation.json` `calib_dev.accuracy`; `ratchet_g1{0,4,5,6,7}-*.json` `gate1_summary_bs[*].paws`; `judged_g17.json` `transfer`, `baseline_transfer`; scratch t-tests on seed means | Medium | High | The next generation changes the data recipe or the schedule (section 7), not the seeds; the roadmap's D4 note is updated from "about 1 pt calib-dev and 3 pt PAWS" to "1.4 pt and 5 pt against g10-m1 over 12 runs, of which the needle block itself accounts for at most 0.5 and 2". |
| G17-4 | JevBench anchor fails at parity | `probe_ckpt`'s JevBench mean equals the best-ever mean to the item (delta 0.000, 101 of 231 items' mean correctness over 4 seeds on each side) and the anchor FAILs because the item-paired CI's half-width (3.25 pt) exceeds the 3.0 pt bound. Over the 14 recipes judged since g10 the half-width was 2.9-3.7 pt (mean 3.2): the anchor is passable only with a positive delta (the 7 passes: +0.5 to +2.0; the 7 fails: -1.8 to 0.0, none of them outside G2's -6.5 pt), and a true-null recipe passes it 35-47 % of the time (section 5). The amendment says the anchor is "the recipe mean not below the best-ever mean" - which this recipe satisfied - and lists it among the criteria that must pass. Decided per the rule, never used for selection; the rule is the defect. | `scripts/ratchet.py:37,72-90,116-126` (locked); `ratchet_g1*-*.json` `criteria.G2_anchor`; scratch recomputation with the ratchet's own item bootstrap and a seed-and-item one | Medium | High | Section 5: a drift bound on the point estimate plus G2's statistical guard, as a specification and the exact diff, for the engineer to approve before any hash-lock change. |
| G17-5 | PAWS: "training fatigue" is not supported | Every recipe since g10 has trained 6 epochs at `lr_encoder` 1e-4, cosine to zero after 5 % warm-up, `consist_weight` .5, `margin_weight` .5, `band_gate` gold (14 of 14 recipe specs); across those identical schedules PAWS ranged from .198 (`train_h3`, g10-stab) to .361 (`train_r3_gold`), so the schedule does not set the PAWS level - the data file does. The errors are symmetric and the operating point is unmoved (yes-rate .487-.528 on a 50 % suite; miss on gold-yes .18-.30 ~ false-yes on gold-no .21-.35 in every run), so it is a loss of discrimination, not a threshold shift. The cap override cannot carry it: PAWS exposure per item is fixed by the epoch count (6 passes in every file), and its share per step fell from 6.4 % (h3) to 6.2 % (r6) to 5.9 % (r7). The margin / consistency terms are inert on PAWS: 3,051 cgroups in the block, 2,929 singletons, 65 multi-member groups with disagreeing gold (2 % of the block's items can receive the hinge) - and constant since g10. Seeds are the second component: per-run SD 4-9 pt on the KD mixes against 1.8-2.6 on h3 and 1.8 on r5, bimodal (G17-2). What the record cannot do is tell fatigue (a fall late in the run) from competition (never fit as well) - no run of the series has a per-epoch PAWS reading; the probe traced injection only. | `research/v2-17m/generations/g1*.json` `train`; `src/mayaz/train/loop.py:23-46,100-109`; `data/mayaz_v2_17m/report_train_{h3,r4_gold,r5_kd,r6_kd,r7_needle}.json` `by_block`; scratch over the PAWS rows of 20 prediction files (`paws_like`, yes-rate, error by gold); scratch over `train_r7_needle.jsonl` `meta.cgroup` | Medium | High | Section 6: a zero-holdout per-epoch training-block trace (PAWS, injection, applies accuracy at the raw weights, plus calib-dev by epoch) in the `on_epoch` hook, recorded only, and one pre-registered schedule arm. |
| G17-6 | D3 did not replicate (good news) | Pre-registered: fact within 1 pt of g16 on the yes/no set and the proxy. Observed: yes/no fact g17 .646 / .648 vs g16 .628 - +1.9 pt, item CI [+0.4, +3.5] (8 vs 4 runs, paired on the 789 fact items); vs g14 .660, -1.3 pt, CI [-2.9, +0.1]; vs g10-m1 -1.1, CI [-2.9, +0.7]. Proxy fact g17 .569 / .571 vs g16 .546 (+2.4) vs g14 .580 (-1.0). The prediction failed in the direction of no cost: g16's -3.3 pt was mostly its seeds; the block's BoolQ cost, if any, is ~1 pt and inside noise. By the amendment's own clause the block stands and g18 does not rebuild it from classification / NLI sources. | `runs/v2gen_g1{6,7}/yesno/*.json`, `runs/cpujob_yesno_g14/yesno_scores/*.json`, `runs/cpujob_yesno/yesno_scores/g10-m1-*.json` (`by_family`, `correct`), `data/yesno_dev/*.jsonl` family ids; `runs/v2gen_g1{4,6,7}/proxy/*.json` `score_by_family.fact` | Low | High | Close D3; record the non-replication in the roadmap's Gen D'' entry. |
| G17-7 | Seed 7 was weak twice | The two s7 runs are independent trainings (G17-2) that share only the data order and the dropout stream, and both are the weak run of their arm on injection (.398, .298; the other six .082-.160) and the strong one on PAWS (.201, .205; the other six .261-.304). One pair is not evidence, but it is free to test: the series' 8 runs over .40 fell on seeds 0, 1, 1, 3, 3, 2, 2, 0 (each seed twice, on different files - uninformative), while g17 is the first time one seed was run twice on one file. | `ratchet_g17-*.json` `gate1_summary_bs`; `scripts/run_v2_candidates.py:53-57`; `src/mayaz/train/loop.py:170-171` (`plan_epoch(..., cfg.seed, ...)`) | Low | Medium | If g18 keeps 4 seeds, include seed 7 and pre-register "s7 injection error above the recipe's median" as a reported prediction; a second hit makes the data order a lead on the collapse, a miss closes it. |
| G17-8 | Record precision | (a) `reason` prints "G2_anchor" bare while the other clauses carry their numbers (D10 family). (b) `times` records the amendment in +05:30 and the JevBench row in Z; the comparison is tz-aware and correct, the record reads as if the row came first. (c) `floor_report` marks `noise` and `wide_k` "ci_not_recorded" on the replicate where the locked ratchet passed them (delta 1.3 / 1.1 pt over a 1.0 pt floor, CI including 0); "passed by CI under the pooled floor" is what happened. (d) The roadmap's Gen D'' entry has the spec and no result (the verdict commit changed no doc) - D7 re-opens for g17. (e) D9's line in the data report was not added (the roadmap carries it). (f) The judge's yes/no `by_family` deltas (+9.5 / +10.1 adequacy) are balanced-accuracy deltas; the raw-accuracy deltas on the same files are +16.6 / adequacy and -1.1 fact vs g10-m1, which the record does not label. | `v2_judge_generation.py:111-131,588-600,558-575`; `judged_g17.json` `contrast_diagnostics.by_family`; `doc/V2_17M_ROADMAP.md:208-211` | Low | High | Print delta, CI and rule for the anchor in `reason`; one time zone in `times`; a third state in `floor_report`; the Gen D'' result line with G17-1/2/3/6; label the contrast metric in `by_family`. |

Verified as claimed (no finding): `sha256sum -c research/IMMUTABLE.sha256` 24/24 OK (from the repo root); `git diff
11b1b6e..HEAD` on `IMMUTABLE.sha256`, `scripts/ratchet.py`, `src/mayaz/eval`, `src/mayaz/proxy.py` empty; `ruff
check` clean on the 9 changed files; 0 `Co-Authored-By` / `Claude-Session` trailers in 5 commits; the recipe key
carries `probe` in judge and stager alike (`recipe_key`, `kaggle_stage_v2gen.py:93-95`; `group_recipes` keeps the
two arms apart - test added); `split_probe` is deterministic and salted, holds every item of a held group out of
every block, is identical across the 8 runs (same `groups_sha256`), and `train_items` 53,260 in every summary; the
rollback snapshot is a CPU copy of the state dict taken at the best epoch with ties to the latest, `rollback_choice`
and `InjectionProbe.__call__` agree on "latest of ties" (`max` over `(recall, epoch)`; `>=`), `finish` restores it
only when the rule says so (tested); the probe refuses EMA (`run_v2_candidates.py:127`); `on_epoch` fires after
every epoch with the raw weights in training mode (tested) and `predict` hands the mode back; parity argmax 1.0 and
max |dlogit| <= 1.5e-5 on all 8 exports; `label_rss` renames the criterion and reports `rss_replay` PENDING (no
replay of a g17 run exists; `replay_512_g14.json` is picked up when the cids match - tested); `record_times` reads
the amendment's add-commit (`--diff-filter=A`) and the min `ts` of the recipe's rows; `gate1_floor_report` and
`seed_floor_criterion` compute the baseline-only floor with the locked `robust_scale` and never decide
(`floor_decides: "pooled"`; `would_pass_baseline_floor` false on PAWS and calib-dev for both arms, i.e. D4's floor
would not have changed g17's outcome); `transfer_readings` buckets JevBench by `usage.input_tokens` at 0 / 200 / 400
(131 / 32 / 68 items) and reads the proxy families from `score_by_family` (both reproduce for g14, g16, g17 and
the baseline); `needle_split.source_sha256` is the same b4c4e82b for recipe and baseline; `G1_seed_max` applies the
amendment's .40 bound to `gate1_summary_bs`; `G1_stability` still carries the yardstick-inherited allowance of 1
(reported next to the absolute rule, as D10b asked); `attempts_against` 12; the training sha 640d08a0 travels from
the r7 report into the judged record (B12); g17's `generation.json` entries carry the probe split and trace; the
JevBench per-seed accuracies (.437 / .433 / .416 / .398 and .437 / .437 / .459 / .416) reproduce from
`results.jsonl` and the anchor / G2 numbers from the ratchet's own item bootstrap; the yes/no contrast (+3.9 /
+4.0 pt balanced accuracy, item CI [+1.4, +6.4] / [+1.4, +6.6], MDE 3.7) matches the score files; the timeline in
section 1.

## 3. Status of prior items

| Item | Status | Where |
|---|---|---|
| D1 injection seed collapse: no training-side trace | Instrumented and closed as an experiment: the probe exists, ran on 8 runs, and carries no information about the Gate 1 outcome (G17-1). 0 of 8 runs over .40 (series 8 of 56, 14 %; P(0 of 8) under the series' rate = .29, so no evidence the rate changed); s7 at .398 / .298. The collapse itself is open and now points at the block's wording coverage. | `train_summary.json` `probe`, `judged_g17.json` `probe` |
| D2 needle target in-distribution | Closed: roadmap note, transfer readings in the judge (`transfer`, `baseline_transfer`), pre-registered and met again (flat) | `v2_judge_generation.py` `transfer_readings`; roadmap Gen D' |
| D3 BoolQ cost of the block | Closed, did not replicate (G17-6); the block stands by the amendment's clause | `judged_g17.json` `contrast_diagnostics`; yes/no and proxy files |
| D4 floors and the g14 debt | Closed in the judge (`floor_baseline_only`, `would_pass_baseline_floor`, `floor_report`); the roadmap note stands; the reading is revised by G17-3 (recipe-level, not one seed) and G17-2 (MAD floor vs bimodal slices) | `seed_floor_criterion`, `gate1_floor_report` |
| D5 JevBench anchor | The amendment now says what the anchor is; the rule failed exact parity in g17 (G17-4); proposal in section 5 | `g17.amend.json`; `ratchet_g17-probe_ckpt.json` `G2_anchor` |
| D6 RSS vs the deployment path | Closed in the judge (`rss_jevbench`, `rss_replay` PENDING); the allocator decision and the replay of a promoted recipe remain for Phase 6 | `label_rss` |
| D7 roadmap fidelity | Closed for g16 (Gen D' entry with result and audit readings); re-opened for g17 (spec without result, G17-8d) | roadmap 198-211 |
| D8 needle source unlocked | Closed by sha in the record; the file is still not in the lock (C10 / Q12 stay open) | `needle_split.source_sha256` |
| D9 segment hits | Roadmap line added; the data-report line was not (G17-8e) | roadmap 207 |
| D10 record precision | (a) threshold in `reason`: closed; (b) the g14 / g16 rule difference is in the amendment's confounds: closed; (c) times in the record: closed (B9 closed with it). New instances G17-8 | `failed_reason`, `record_times` |
| C2 / C11 / R3 RSS, latency, memory at 1,536 | Unchanged (PENDING in the judge; no replay since) | - |
| C7 absolute injection rule | In force; decided nothing this time (0 of 8 over .40); its false-fail rate under the series' per-run rate stays ~46 % per 4-seed recipe | `G1_seed_max` |
| C8, C9 | Closed, not exercised | - |
| C10 / Q12 unlocked judge inputs | Open (sha'd, not locked) | - |
| Q16 `valid_weight` needs onnx | Open | `v2_judge_generation.py:61` |
| B5 / Q11 | Re-opened for g17 (D7) | - |
| B9 amendment timing | Closed (`times`) | - |
| B10, S3-S11 | Unchanged (out of scope) | - |

## 4. The Arm 2 decision and the holdout

**Recorded:** the engineer abandons Arm 2 (the `probe_ckpt` checkpoint rollback rule) after g17; stated reason:
holding out the probe data did more harm than good.

**The reason, tested.** Both arms held out the same 329 items (99 base, 4 noise, 218 injection, 8 needle, 0 PAWS,
0 applies, 0 helpsteer2 / wanli; 0.6 % of the file; 30 of 5,022 steps); g16 held out nothing. Three comparisons:

- *Arm vs arm (same holdout, same seeds):* PAWS +1.8 pt, calib-dev -0.5 pt, injection -5.1 pt, JevBench +1.6 pt.
  The holdout is identical on both sides, so none of this is the holdout; it is the run-to-run noise of one recipe
  at fixed data (G17-2). The PAWS gap between the arms cannot be attributed to the holdout.
- *g17 vs g16 (holdout vs none, different seeds):* PAWS .2626 (8 runs, SD .039) vs .2383 (4 runs, SD .058) =
  +2.4 pt, t ~ 0.75; calib-dev .7583 vs .7566 (+0.2 pt); needle .529 vs .546 (-1.7 pt, better); injection .169 vs
  .192 (better; .169 vs .077 without g16's collapsed s0 - worse by 9 pt, but that is s7 twice, G17-7, against a
  per-run SD of 10 pt on this slice); yes/no fact +1.9 pt (better, G17-6). No slice moved against g16 beyond its
  run noise, and the one that is closest to it (PAWS) had no items held out. The data cannot attribute the PAWS
  gap between g17 and g16 to the holdout either; what it can say is that the holdout removed nothing PAWS-related
  and that the gap is the size of a seed effect.
- *What the holdout bought:* nothing (G17-1).

So "did more harm than good" is not supported as a reading of harm; it is supported as a reading of good - there
was none. **Dropping the holdout from the next generation is safe:** it restores the g16 training set byte for
byte (53,589 items, 5,022 steps, the same shuffle plans for a given seed), the record of 12 runs on r7 shows no
slice that the holdout improved, and the injection block gets its 218 items back. What it costs is the per-epoch
injection trace, which carried no information at this design.

**Recommendation on the probe:** drop the *held-out* probe. Keep the `on_epoch` hook (it is correct, tested, and
restores training mode) and give it a zero-holdout payload: accuracy at the raw weights on the training file's
PAWS, injection and applies blocks (a fit measure, never a selection signal; ~6k items, about a minute an epoch)
and calib-dev accuracy by type per epoch (already the judge's dev set; recording it per epoch selects nothing as
long as the shipped epoch stays the last). That trace is what sections 5 and 6 need and what D1 asked for; the
held-out injection probe was the wrong instrument for both.

## 5. The JevBench anchor: operating characteristics and a repaired rule

*Self-run on JevBench public items, unofficial; never used for selection.*

**What the code does** (`scripts/ratchet.py:72-90,116-126`, locked). `judge_jev` takes, per item, the mean
correctness over the baseline's seed runs and over the candidate's (4 and 4 here), forms the per-item difference
x_i, bootstraps the 231 items 2,000 times and reports the 2.5 / 97.5 percentiles of the mean. G2 passes if the
lower bound exceeds -6.5 pt. `judge_anchor` repeats this against `best.json`'s `anchor_jev` runs and, when the
candidate has >= 2 runs, passes if the lower bound exceeds -3.0 pt; a single candidate run keeps the -6.5 pt
width. Since g10-m1 is both incumbent and best-ever, the two criteria carry identical numbers and the anchor's only
effect is the tighter bound.

**Half-width at n = 231.** Empirically 2.9-3.7 pt over the 14 recipes since g10 (mean 3.2; g17 3.6 / 3.2). The
per-item paired difference of two 4-seed means has SD ~ .25, so the half-width is ~ 1.96 x .25 / sqrt(231) = 3.2
pt; it does not depend on the recipes being compared, only on n and the seed count.

**Pass probability for a true-null recipe.** With the items fixed, what varies between replications of a null
recipe is its seeds: the per-seed SD of JevBench accuracy is 0.6-5.1 pt across the 14 recipes (median 2.2), so a
4-seed mean has SE ~ 1.1 pt and the observed delta of a null recipe has SD ~ 1.1-1.6 pt (the 14 observed deltas
have mean +0.2 and SD 1.3 pt - a series of near-null recipes). The anchor passes iff delta_hat > h - 3.0; at h =
3.2 that is delta_hat > +0.2 pt: 43-45 %; at h = 3.6 (the replicate's): 30-36 %. Observed: 7 of 14.

**True gain needed to pass reliably.** 90 %: delta >= (h - 3.0) + 1.28 x 1.3 ~ +1.9 pt (h 3.2) to +2.3 pt (h 3.6);
95 %: +2.3 to +2.7 pt. A benchmark that "never selects" is demanding a +2 to +3 pt true gain over the best model
ever trained, every generation.

**Options weighed.**

| Rule | Null pass rate | Series (14 recipes) | Verdict |
|---|---|---|---|
| Current: item CI lower > -3.0 | 35-47 % | 7 pass, 7 fail (fails: -1.8 ... 0.0) | parity fails half the time |
| Seed-and-item bootstrap, lower > -3.0 | < 10 % (half-widths 4.3-6.1 pt: g14 [-4.6, +7.6], g16 [-6.7, +2.8], g17 [-6.6, +3.7] / [-4.8, +4.3]) | ~0-2 pass | worse; rejected |
| Seed-level paired t (4 vs 4), lower > -3.0 | ~50 % (SE 1.1-1.8 pt, t_6 half-width 2.7-4.4) | ~6 pass | underpowered at 4 seeds; rejected |
| Non-inferiority margin sized to the CI: lower > -(3.0 + h) ~ -6.2 | ~95 % | 14 pass | this is G2 (-6.5); redundant |
| **Proposed: point drift bound AND G2's guard: delta > -3.0 pt and item CI lower > -6.5 pt** | ~97 % (delta_hat > -3.0 with SD 1.3; the guard binds only when the CI is unusually wide) | 14 pass (min delta -1.8, min lower -5.2) | makes the anchor what R16 says it is |

The proposed rule's operating characteristic is that of a drift bound: a recipe truly 3 pt below best-ever passes
half the time, one 5 pt below ~6 %, one at parity ~97 %; cumulative drift through successive promotions is capped
at 3 pt from the best-ever mean, which is R16's purpose, and a real item-level regression still fails G2. JevBench
remains no-regression only.

**Specification.** `G2_anchor` (recipe mean, >= 2 runs) PASSes iff (i) the recipe's JevBench mean, paired per item
with the best-ever runs, is not more than 3.0 pt below the best-ever mean (point estimate), and (ii) the item-paired
95 % bootstrap CI of the difference has its lower bound above -6.5 pt (G2's bound). A single candidate run keeps
the current single-run rule. `best.json`'s `anchor_jev` and `anchor_jev_acc` are unchanged.

**Exact intended diff** (`scripts/ratchet.py`; not applied - the engineer approves, then re-hashes line 26 of
`research/IMMUTABLE.sha256` and records the rule version in the next amendment):

```diff
-ANCHOR_MIN_LO = -0.03  # recipe mean (>= 2 runs) vs the best-ever run(s): paired CI is about +-3 pt (Fable P6)
+ANCHOR_MAX_DRIFT = -0.03  # recipe mean (>= 2 runs) may not sit more than 3 pt below the best-ever mean: a point
+# bound (R16 drift guard). Fable G17-4: the item-paired CI's half-width at n = 231 is 3.0-3.7 pt, so the former
+# "CI lower bound > -3 pt" failed exact parity; the item CI still guards at G2's width.
@@ def judge_anchor(anchor: list[Path], b: list[Path]) -> dict:
     r = judge_jev(anchor if len(anchor) > 1 else anchor[0], b if len(b) > 1 else b[0])
     if len(b) >= 2:
         lo = r["ci95"][0] if "ci95" in r else float("-inf")
-        return {**r, "status": "PASS" if lo > ANCHOR_MIN_LO else "FAIL",
-                "rule": f"vs best-ever run (recipe mean): CI lower bound > {ANCHOR_MIN_LO * 100:+.1f} pt"}
+        ok = r["delta"] > ANCHOR_MAX_DRIFT and lo > JEV_MIN_LO
+        return {**r, "status": "PASS" if ok else "FAIL",
+                "rule": (f"vs best-ever run (recipe mean): delta > {ANCHOR_MAX_DRIFT * 100:+.1f} pt and "
+                         f"CI lower bound > {JEV_MIN_LO * 100:+.1f} pt")}
     return {**r, "rule": f"vs best-ever run: CI lower bound > {JEV_MIN_LO * 100:+.1f} pt"}
```

`tests/eval/test_ratchet.py::test_anchor_bound_is_tighter_for_recipe_means` keeps its `"-3.0" in rule` assertion
and gains `status == "FAIL"` for its two -3.5 pt runs and a `status == "PASS"` for two runs at parity; the docstring
of `judge_anchor` ("would fail at parity") is updated to say the point bound is the drift guard. Unlocked and
separate: `v2_judge_generation.py` `failed_reason` prints the anchor's delta, CI and rule (G17-8a). Under the
proposed rule the g16 and g17 verdicts are unchanged (PAWS and calib-dev still fail).

## 6. PAWS: the fatigue hypothesis against the alternatives

**The evidence, in one place.** Recipe PAWS error (Gate 1, 1,500 items, 50 % gold-yes), per seed:

| File | Recipe(s) | Epochs / lr / schedule | PAWS per seed | Mean | Run SD | Steps |
|---|---|---|---|---|---|---|
| train_h3 (50k; PAWS 6.4 %) | g10-m1, g10-stab | 6 / 1e-4 / cosine | .196 .235 .206 .197; .170 .190 .203 .231 | .204 | 1.8-2.6 pt | 4,688 |
| train_r3_* (50k, r2 relabelled) | g11-gold / kd / perm | same | .335-.409; .211-.386; .263-.431 | .361 / .310 / .325 | 3-9 pt | 4,688 |
| train_r4_* (50k; +helpsteer2, wanli; base -3,800) | g12-gold / kd | same | .201-.269; .179-.284 | .224 / .224 | 3-5 pt | 4,688 |
| train_r5_kd (50k; injection 2,180; base -4,889) | g13-kd | same | .181 .207 .213 .223 | .206 | 1.8 pt | 4,688 |
| train_r6_kd (51.1k; base -3,800; PAWS 6.2 %) | g14, g15 x 2 | same | .186-.291; .177-.325; .185-.276 | .238 / .256 / .213 (12 runs .236) | 4.2-6.7 pt | 4,790 |
| train_r7_needle (53.6k; +2,500 needle; PAWS 5.9 %) | g16, g17 x 2 | same | .207-.325; .201-.285; .205-.304 | .238 / .254 / .272 (12 runs .254) | 3.6-5.8 pt | 5,022 / 4,992 |

Same schedule in every row (`generations/g1*.json`; `TrainConfig` cosine with 5 % warm-up, the final epoch at
near-zero lr). Errors symmetric in every run (miss on gold-yes .157-.299 against false-yes on gold-no .205-.352,
yes-rate .487-.546, mean P(yes) .49-.54): a loss of discrimination, not a drifting threshold. Margin / consistency
terms: 65 PAWS pairs with opposite gold out of 3,177 items can receive the hinge, 57 agreeing pairs the KL
(`meta.cgroup` is a singleton on 2,929 items); constant since g10.

**Fatigue (overtraining over 6 epochs at 1e-4).** Not supported. The schedule has been constant for 14 recipes
while PAWS moved from .20 to .36 and back with the data file; step counts moved 7 % (4,688 -> 5,022) while PAWS
moved +5 pt and r3's +10-15 pt came at 4,688 steps; the final epoch runs at near-zero lr under the cosine, which
is the opposite of what an overtraining story needs. What fatigue would predict and nothing in the record can
check - a PAWS reading that peaks mid-run and falls by the last epoch - was never measured (no run has a per-epoch
PAWS trace; the probe traced injection and was flat). So: not supported, not excluded; untested by design.

**Dilution / cap override.** Not supported for the exposure: each PAWS item is seen 6 times in every file; the
share per step fell 8 % relative (6.4 -> 5.9 %), which cannot carry 5 pt. Competition (gradients from the added
blocks between PAWS passes) is the live alternative and the record cannot separate it from fatigue without a
per-epoch trace.

**Seeds.** The second component: per-run SD 4-9 pt on the KD mixes against 1.8-2.6 on h3 and 1.8 on r5, with two modes
(.20-.21 and .26-.33) - the same instability pattern as injection, and the reason a 4-seed PAWS mean has an
MDE of ~5 pt while the locked floor is 1.1 pt (G17-2).

**Loss settings.** Inert on PAWS as the data stands (2 % of the block paired) and unchanged since g10: not a cause
of the change, but a lever (pair the PAWS block's cgroups and the existing hinge acts on all of it).

**Where the debt came from.** calib-dev fell at r4 (.772 -> .760; r3 at identical items with KD vs gold targets
reads .7635 vs .7587, so the soft labels are not the cost - the composition is: base items dropped for helpsteer2
/ wanli) and has not recovered (r5 .760, r6 .7625, r7 .758); PAWS rose at r6 (+3.2 pt over h3, t ~ 2.0; r5 was
.206) and r7 (+1.9 more, t ~ 1.0). The r5 -> r6 change is 1,089 base items re-added from the hard sources with the
same relabel; not a PAWS mechanism, and r5's four runs are the only tight ones on a KD mix.

**Pre-registrable fixes, each with its prediction** (all judged against g10-m1 under the g16 rule; the needle
target is in-distribution and expected to clear in every arm):

1. *Epochs 6 -> 4, schedule and lr unchanged* (the fatigue test; -33 % GPU). If fatigue: PAWS -2 pt or more
   (toward .21), calib-dev flat or up, the per-epoch training-PAWS trace peaks before the last epoch in the
   6-epoch control. If competition / never-fit: PAWS within its floor of r7, visible needle -3 to -5 pt, calib-dev
   -0.3 to -1 pt (undertrained).
2. *Pair the PAWS block* (data: build `meta.cgroup` pairs so the hinge and KL act on the whole block; no new items).
   Prediction: PAWS -2 to -4 pt in every seed, no other slice moves beyond its floor; a fatigue story predicts
   nothing here, a discrimination story predicts the gain.
3. *PAWS sampling-share floor* (oversample to 8 % per step). Prediction: -1 to -2 pt; weak prior (the share moved
   8 % relative); rejected as a first test.
4. *Early stopping on a non-held-out signal.* No such signal exists: in-pool signals sit at ceiling (G17-1) and
   calib-dev is the judge's dev set; stopping on it is selection. Rejected.
5. *The no-drop mix* (restore h3's 3,800 dropped base items under the cap override: ~57.4k items). Prediction:
   calib-dev back within g14's (>= .762), PAWS unchanged (the r5 / r6 reading says base items are not the PAWS
   lever). Targets the calib-dev debt, not PAWS.

**Which first.** Plainly: fatigue is not supported by anything in the record, and I would not have raised it. If
one change is tested first, it should be (1) *with* the zero-holdout per-epoch trace of section 4 recorded in the
same run, because it is the only single knob that settles fatigue in both directions, it is cheaper than the status
quo, and the trace it produces (training-PAWS accuracy by epoch at the raw weights) also reads the competition
story: a trace that is high and flat while Gate 1 PAWS stays .25-.27 says the block is fit and does not generalise
to the suite - which sends g19 to (2), the data-side lever with the mechanism behind it. Running (1) and (2) as two
arms is two attempts; the engineer decides whether the count (12) can bear it.

## 7. Before the next generation

**Fix first (small code, no training):** the anchor rule as specified in section 5 (hash-locked; approve the diff,
then re-hash), G17-8 (anchor numbers in `reason`, one time zone, the third `floor_report` state, the Gen D'' result
line, the contrast metric label), and the `on_epoch` payload of section 4 (drop `split_probe` from the training
path; record training-block accuracies and calib-dev by epoch; `tests/train/test_probe.py` goes with the probe or
stays for `rollback_choice` if the engineer keeps the function).

**What the record now supports.** The needle target is beaten by data, replicated on 12 runs, in-distribution, and
done: no further generation needs to target it. The injection collapse is a wording-coverage problem of the block
(G17-1), not a schedule problem, and a checkpoint rule cannot fix it. The no-regression side is where every r7
attempt dies and will keep dying: calib-dev -0.4 pt under the threshold on average (G17-3), PAWS +4.5 to +6 pt over
g10-m1 with a floor a third of its run noise (G17-2), and an anchor that fails parity (G17-4). Two of those three
are rules, not models, and should be settled before the thirteenth attempt.

**g18, one recipe, four seeds (4, 5, 6, 7 - G17-7), `train_r7_needle` byte-identical, no holdout, 512 head-only,
plain M1, `head_seed` 0, judged against g10-m1 under g16's rule with the repaired anchor if approved:** epochs 4
(section 6, fix 1), the per-epoch trace recorded, pre-registered predictions as listed, plus: visible needle >= .60,
hidden <= .33, injection 0-2 of 4 over .40 with s7 above the median (reported), transfer flat, yes/no fact within
1.5 pt of g17. If PAWS does not move, g19 is the paired PAWS block (fix 2); if calib-dev is the remaining miss, the
no-drop mix (fix 5) with the cap override extended and a scan on a Kaggle CPU job. Nothing above touches a locked
evaluator except the anchor diff, which waits for approval; `research/IMMUTABLE.sha256` stays as it is until then
(24/24 OK today).

## 8. Counts

Critical 0, High 2 (G17-1, G17-2), Medium 3 (G17-3, G17-4, G17-5), Low 3 (G17-6, G17-7, G17-8).
