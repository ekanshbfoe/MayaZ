# Fable audit: V2 17M after g21 (the listwise loss on r9)

Independent, read-only audit, 2026-10-25, of `176d0d5..9cbd58a` (8 commits, 14 files: the post-g20 audit, the judge's
`gpu_start` / `record_times` reading of `gpu_util.csv` and the closed file handles, the Gen G result line and the D9
fields, the listwise term in `src/mayaz/train/aux.py` / `loop.py` with five tests, the g21 spec and amendment, the
kernel heartbeat, the g21 verdict) on `v2-research`, against `doc/V2_17M_ROADMAP.md` rev. 2 and the earlier audits
(`FABLE_AUDIT_G20.md` G20-1..4, `FABLE_AUDIT_G19.md` G19-1..5, `FABLE_AUDIT_G18.md` G18-1..6, `FABLE_AUDIT_G17.md`
G17-1..8, `FABLE_AUDIT_G16.md` D1-D10, Gen C / Gen B / Phase 0 / 1). HEAD was 9cbd58a throughout. "Verified" = read at
the cited line or produced by the cited command on this box (`.venv`, `nice -n 15`, no GPU, no Kaggle, no downloads,
no model inference; the 57.4k training file r9 was streamed twice for option-count, block and target-order aggregates
only; the 8 Gate 1 prediction files of g21 and g10-m1 were read one at a time and reduced to id / choice / probs
before the locked bootstrap; the train summaries, proxy, yes/no and JevBench result files of g10, g14, g16-g21 read
locally for aggregates; the nine Gate 1 suites read for their option counts and `meta.kind` only). Aggregates only; no
item text, per-item prediction or address appears here. The sealed halves, the pressure set and calib-holdout were not
opened; the JevBench files were read for accuracy, timestamps and memory samples only; calib-dev was not opened.

Engineer decisions taken as given (2026-10-25, after the post-g20 audit): g21 as one recipe `listwise` on
`train_r9_nodrop` unchanged (sha 4c34387c), seeds 4-7, `head_seed` 0, 6 epochs, g16's lr and schedule, the PAWS block
and pair contrast term unchanged, ONE change on top of g20: `aux.listwise`, the Plackett-Luce NLL of the target's
strict option order on items with >= 3 options (top 3 ranks, a rank counts only with a target gap >= .05 over its
neighbours, weight .3), two-option items untouched by construction; recorded as post hoc (g20's branch (c) named 32M
or 8 epochs, both unsupported per G20-2); judged against g10-m1 under g20's rule exactly; predictions by calib-dev
type and proxy family, a refuting pattern and an ordered partition of next steps ("first match decides")
pre-registered in `g21.amend.json`. 16th recipe judged against g10-m1.

## 1. Verdict

**PASS.** The g21 verdict is correct and reproduces from the raw run files under the pre-registered rule: FAIL,
nothing promoted. Every Gate 1 slice of all four runs matches `gate1_summary_bs` to machine precision (`G.summarize`
on each prediction file, max |diff| 0.0), the pooled floors reproduce to five decimals (`recipe_floor`: condaqa
.05937, injection .08454, needle .01340, the rest under the .01 minimum), and the locked `recipe_bootstrap` (n = 500,
seed 0) returns the record's deltas and CIs exactly (injection +9.88 pt, CI [+3.70, +17.28]; ood +3.12, CI [+2.17,
+4.27]; needle -9.38, CI [-13.96, -5.15]; PAWS -4.68, CI [-6.01, -3.27]; CondaQA +5.34, CI [+2.96, +7.61]; noise
+0.86, CI [-0.31, +2.05]; applies +0.46; wide_k -0.63; order 0). Four fails, as recorded. (i) calib-dev .76046 (the
mean of .7574 / .7696 / .7567 / .7582) against the threshold .76196: 0.15 pt short, as g20 was 0.12 pt short. (ii)
`G1_others` on injection: .223 -> .322, +9.9 pt over the pooled floor .085 (the candidate's own spread widens it;
baseline-only .058). (iii) `G1_others` on ood: .086 -> .118, +3.1 pt over the .01 floor, CI entirely above +2 pt.
(iv) `G1_mean_regression` on injection: +9.9 pt > .058, slice-only CI [+3.82, +17.29], `worse` true. `G1_stability`
passes by its letter: one seed over .40 (s6 .438) against an allowance of 1, with s7 at .388.

Everything else passes or clears. The needle target: .634 -> .541 (-9.4 pt); visible .434 -> .650 (seeds .621-.689),
hidden .314 -> .316 on the same 103 / 137 items (source sha b4c4e82b both sides). PAWS .1617 (seeds .172 / .165 /
.150 / .159; same-bag .195 -> .157, different-bag .222 -> .167): -4.7 pt, every seed under .20, the mean under .17 as
registered. CondaQA +5.3 pt inside the pooled floor .059 (baseline-only .031; `passed_by_pooled_floor`, G20-3's
third reading of the line, see G21-5f). wide_k, applies, noise, order within floors (noise +0.9 pt against a .01
floor, CI [-0.3, +2.1]: the closest pass). Proxy selection score (half A) .6421 (seeds .646 / .631 / .640 / .651)
against .6543, threshold .6410: PASS by 0.11 pt (g20 passed by 0.5). JevBench (*self-run on JevBench public items,
unofficial; never used for selection*): per-seed .4589 / .4589 / .4719 / .4416 reproduce from `results.jsonl` (231
rows each) and equal each `summary.json`; recipe .4578 vs .4372, +2.1 pt, item CI [-1.2, +5.1]; G2 PASS, repaired
anchor PASS. RSS on the JevBench path: peaks 299.4 / 315.7 / 327.4 / 335.2 MB from the four `memory.json`, the
record's 335.2 the largest, limit 400. Yes/no +3.2 pt (reported): .5837 -> .6162 balanced accuracy, item CI [+0.6,
+5.8]; by family adequacy .517 -> .621, fact .630 -> .613, both reproduced from the per-family balanced accuracies of
the score files.

The pre-registration is credible and the kernel start is in the record, read by the judge this time (G20-4c
closed). Commit times (UTC): the judge's time reading 05:24:29, the Gen G result line 05:25:24, the listwise term
05:28:41, the spec and amendment 05:43:22 (`70cfede`; `times.amendment_committed` agrees), the heartbeat 09:33:37
(`c43d182`, 19 lines of logging in `kaggle/v2gen/run_v2gen.py`, G21-5c); `gpu_util.csv` shows both GPUs idle at
10:37:10 and busy from 10:38:10 (`times.first_gpu_use`, 4 h 55 min after the amendment, 65 min after the heartbeat
commit) to 11:14:41 / 11:15:41 (mean utilisation 90 / 88 % while busy, peak memory 3.6 / 3.8 GB, 212 samples 30 s
apart, no gap), the first JevBench row 11:00:37 and the last 11:26:39, the kernel's `done` mark at 3,265 s (54.4 min)
and the verdict committed 13:16:27. `amendment_before_results` and `amendment_before_gpu` both true. No
lock-affecting code changed: `sha256sum -c research/IMMUTABLE.sha256` 24 / 24 OK, and `git diff 176d0d5..9cbd58a`
touches none of `research/IMMUTABLE.sha256`, `scripts/ratchet.py`, `src/mayaz/eval`, `src/mayaz/proxy.py`,
`data/gate1`. `ruff` clean on the 7 changed Python files; `test_aux.py` and `test_judge.py` 58 pass (5 new listwise
tests, 1 new `record_times` test); no commit in range carries a trailer.

The training is what the record says: `train_r9_nodrop.jsonl` unchanged (sha 4c34387c in the spec, the amendment,
every candidate and the judged record; 57,388 items, 24,070 of them two-option), 5,376 steps, 344,328 samples = 6 x
57,388, `smoke` false, parity argmax 1.0 and max |dlogit| <= 1.5e-5 on all four exports, train 1,045-1,194 s per
run, gates 378-595 s. The term's reach, recounted here from the file: 33,318 items with >= 3 options (27,725 choice,
5,593 score, 0 noul), exactly the amendment's figures; by block base 26,560, ood 2,000, wanli 2,000, needle 1,496,
noise 1,262. What the amendment does not say, and section 4 turns on: of the 27,725 choice items the gap of .05 leaves
1,000 with no strict rank at all (a top tie), 14,583 with exactly one (the term is then -log p(top target): a top-1
sharpening of the soft-CE, not an order), 9,569 with two and 2,573 with three; the 5,593 score items read 820 / 1,807
/ 2,966. The 2,000-item ood training block is reached in full: 1,000 "none of these" golds at target mass .9
(one rank each, the sharpening form) and 1,000 at a flat target (no rank). And the ood *suite* is not a two-option
slice: its 800 items carry 3-14 options (200 each of `control`, `unrelated`, `junk`, `unrelated_none`).

What the generation found. The listwise term in this form moved calib-dev accuracy by nothing at any epoch - the
recipe mean by epoch reads .693 / .733 / .755 / .760 / .763 / .7605 against g20's .681 / .729 / .756 / .763 / .763 /
.7607, by type at epoch 6 choice .8203 vs .819, noul .7124 vs .7129, score .5126 vs .5212 - and halved the model's
expected-calibration error on the same items (ECE .078 vs .136; under-confidence .188 vs .221; choice ECE .121 vs
.185). The cost of that sharpening showed on the two slices whose metrics read confidence: ood, whose primary error is
half "confident on an off-topic input" (.218 / .263 / .195 / .245 against g20's .14-.18; the highest ood error of the
72 runs since g10, whose range was .046-.101), and injection, where all four seeds read worse than g20's worst and
three of four over .25 (section 5). The refuting pattern missed by its routing clause alone (+3.1 pt, t ~ 1.2, n =
150), so the registered partition sends the engineer to a weight change (branch (d)) that nothing in the record
supports, while branch (e) also fires on injection; section 4 reads the partition and section 6 what to do instead.

## 2. Findings

| ID | Area | Finding | Evidence | Sev. | Conf. | Proposed fix |
|---|---|---|---|---|---|---|
| G21-1 | What the term did: sharpening, not ranking; the ood slice was reached, not spared | *Accuracy:* inert. calib-dev recipe mean .7605 vs g20's .7607 on the same file, seeds, schedule and head seed; within 0.4 pt at every epoch from 3 on; by type choice +0.13 pt (predicted >= +0.6), score -0.9 (predicted >= +2), noul -0.05; the per-seed peak epoch moved from {4, 5, 4, 6} to {6, 5, 3 = 6, 5} (the registered ">= 3 seeds at 5 or 6" held) at the same level (.7627 at epoch 5 vs .7631 at epoch 4). The 24-run r7 / r8 / r9 line now reads .7587 against g10-m1's .7720. *Calibration:* ECE .078 (g20 .136, g10-m1 .146), under-confidence .188 (.221 / .209), soft-CE .883 (.895 / .868), Brier .149 (.151 / .139); by type choice ECE .121 / under .161 (g20 .185 / .212), score ECE .071 (.096), noul ECE .083 (.091) with noul Brier .228 unchanged. *Why:* with gap .05 and top-3, 14,583 of the 27,725 reached choice items (53 %) and 1,000 of the 2,000 ood-block items contribute exactly one rank, i.e. weight .3 x -log p(top target) - a hard-target CE on the top option added to the soft-CE: sharpening. 1,000 choice and 1,000 ood items contribute nothing (top tie). Order information beyond the top reaches 12,142 choice and 4,773 score items (29 % of the file), from teacher tails. *Cost:* the ood suite is K = 3-14 on every item and half its error is max-prob >= .5 on `unrelated` / `junk` inputs: .218-.263 against .14-.18 (g20) and .158-.198 (g10-m1); `max_prob_auroc` .911-.929 against .931-.946; `none_of_these_pick_rate` .99-1.0 and `control_accuracy` .78-.825 unchanged. The discrimination is intact; the confidence on off-topic inputs rose by the sharpening, and the 2,000-item ood training block (all K >= 3, half of it "none" at mass .9) was inside the term's reach. The amendment's "every two-option item is untouched by construction" is true and was verified; "applies, noise, ood, wide_k within floors" treated ood as if it were. The term's one registered aim (ordinal / many-option ranking) did not show: calib-dev score -0.9 pt, proxy ordinal -4.7 pt (registered "within 1.5 pt of g20"). | `runs/v2gen_g2{0,1}/gen/generation.json` `calib_dev`, `calib_dev_by_type` (accuracy, ece, under_conf, soft_ce, brier), `trace`; scratch over r9 (strict ranks under gap .05 by type and block; `meta.block`, `target`); `data/gate1/suites/ood.jsonl` option counts and `meta.kind`; `src/mayaz/eval/gate1.py:108-119` `ood`; `ratchet_g*.json` `gate1_summary_bs[*].ood` (72 runs); `g21.amend.json` `loss_change`, `predictions` | Medium | High | Record Gen H as "the listwise term at gap .05 / top-3 / weight .3 is on this data mostly a top-1 sharpening: calib-dev accuracy unmoved at every epoch, ECE halved, ood and injection regress; the loss lever is closed on this locus at this form". Any future registration lists the suites the term can reach by option count (ood, noise, wide_k, needle, order, CondaQA are all >= 3), not by "two-option or not". The calibration gain is a Phase 6 note (temperatures would absorb it), not a promotion argument. |
| G21-2 | The partition is ambiguous and its first match is unsupported | (c) requires calib-dev .758-.763 (yes, .7605), choice within 0.3 pt of .819 (yes, +0.13) and routing within 1 pt of .692 (no, .7233: +3.2); (d) requires choice >= +0.6 (no) *or* routing >= +2 (yes); (e) requires PAWS > .20 (no) or a two-option slice past its floor (yes: injection); (f) otherwise. First match: (d), "one pre-registered weight change, then (c)". *The routing clause is noise.* Routing is 150 items; a single run's binomial SE at .7 is 3.7 pt, the within-recipe run SD on the line .013-.055 (g16-g20) and .044 in g21 (runs .687 / .687 / .773 / .747 against g20's .700 / .660 / .727 / .680); the difference of two 4-seed means has SE ~2.7 pt, so +3.2 is t ~ 1.2. g21 vs g20 by family: routing +3.2, fact +5.3, extraction +3.0, multi-hop +1.0, intent +0.5, NLI -0.9, adequacy -2.0, ordinal -4.7 - four families moved 3-5 pt, two each way, on n = 150-200: the signature of item and seed noise, not of a lever; g17's four routing runs read .680-.813 on one recipe. Both thresholds the partition hangs on (1 pt for (c), 2 pt for (d)) sit under the measurement's own noise, so (c) and (d) are separated by a coin, and the coin fell on (d) with the clause that names the lever's aim (choice) false. *What (d) would buy:* a weight change is one more sharpening step on the same 14,583 top-1 items; the record predicts more ECE gain, more ood and injection cost, no accuracy. *What (e) would buy:* its action - "read the trace and the loss on a PAWS pair" - has nothing to read (PAWS .162, every seed .150-.172, the term provably zero on every two-option item by `min_k >= 3`, tested); the injection regression came through the shared encoder, not through the loss on injection items. The honest landing is (f) with the *content* of (c): the 17M loss side is not the calib-dev lever. | `g21.amend.json` `predictions.listwise.refuting`, `predictions.next`; `runs/v2gen_g1{0,4,6,7,8,9}/proxy`, `runs/v2gen_g2{0,1}/proxy/*.json` `score_by_family`, `correct` (family sizes); `judged_g21.json` `proxy_split`; `src/mayaz/train/loop.py:59-60`; `tests/train/test_aux.py:122-131` | Medium | High | Record the outcome as "(d) and (e) by their letters, (f) by substance"; the engineer records which branch they take and why, before g22 is specced (G19-3 / G20-2 pattern). Do not run the weight change. In future partitions, every proxy-family clause carries its noise: a family of 150 items cannot register a 1 or 2 pt move on four seeds; use >= 5 pt or the family's CI, or make choice (880 items) the sole clause. |
| G21-3 | Injection: a recipe-level regression this time, not the lottery alone | Seeds .283 / .178 / .438 / .388, mean .322 (g20 .080 / .165 / .118 / .073, mean .109; g10-m1 .223 with its s0 at .450). Every g21 seed is worse than g20's worst, three of four over .25; on the r7 / r8 / r9 line before g21 (24 runs) 6 read over .25, so P(>= 3 of 4) under that rate is ~.05. Balanced accuracy .733-.805 against g20's .883-.909 and the healthy g10-m1 seeds' .81-.94: rank is lost, not a threshold; recall by wording falls on the seen wording too (s6 .59, s7 .74 against .93-.96 in g20) and on every unseen one (.51-.63 / .58-.59) - the series' collapse shape (G19-2), at mild depth on three seeds and full on one. The recipe mean .322 is the fifth worst of 18 recipe means since g10 and the second worst of the line after g19's .380. The pre-registered pair of criteria did what G19-2 designed them for: `G1_stability` tolerated the one collapse, `G1_mean_regression` failed the recipe on its mean against the baseline-only floor (+9.9 > .058, CI lower +3.8). *Attribution:* the term touched no injection item (all 1,160 suite items and the 2,180-item training block are two-option; `min_k` 3 enforced; gradient zero on two-option rows, tested) and the training-injection trace is at ceiling in every seed (recall at 95 % benign pass .998-1.0 at epoch 6; G17-1 reconfirmed a fourth time); what the term changed is the shared encoder and head on 58 % of the file. The record cannot separate "the term costs injection generalisation" from "a bad draw at the line's 25 % rate" at four seeds (p ~ .05 is suggestive, not decisive), but the direction and the four-of-four shift are the first time a loss-side change has moved every seed of this slice the same way. | `ratchet_g21-listwise.json` `criteria.G1_others`, `G1_stability`, `G1_mean_regression`, `gate1_summary_bs[*].injection` (error, balanced_accuracy, recall_by_wording); `ratchet_g1{6,7,8,9}-*.json`, `ratchet_g20-nodrop.json` injection per seed; `judged_g21.json` `trace`; `data/gate1/suites/injection.jsonl` option counts; scratch binomial | Medium | Medium | Record as "regressed on the recipe mean; the series' collapse shape; consistent with, not proven to be, a cost of the sharpening term". Nothing to fix in the rule: it measured what it was built to measure. Any g22 that keeps the term must pre-register injection as the slice most likely to fail; a g22 without it inherits g20's clean reading (0 of 4, .109). |
| G21-4 | Implementation and wiring: correct as claimed; the smoke test is blind to the term | Verified (no defect): `listwise` is called with `(logits, mask, target, min_k, gap, w, ranks)` in the signature's positional order (`loop.py:163`, signature `aux.py:120`); it casts to fp32 and masks padding at -1e4 as `soft_cross_entropy` does, so fp16 autocast on the T4 is safe (`logcumsumexp` in fp32); it is weighted by the same `item_weights` as the CE and summed on the same per-item scale ("not yet divided by n"), so the weight .3 is comparable to the hinge's .5; `use = K >= min_k` zeroes every two-option row and `min_k < 3` raises in `TrainConfig`; ties end the order (the cumulative product), the gap applies to both neighbours, `max_ranks` caps at 3; `listwise_weight` 0 skips the call, so every earlier recipe's loss is unchanged (tested). The PL likelihood of the strict order is the textbook one (tested against hand-built sums). Three small things. (a) *The smoke candidate never exercises the term:* `run_v2_candidates.py:121` trains the pre-flight smoke on `train_items[:2000]`, and the first 2,000 lines of r9 are all two-option (the first >= 3-option item sits at index 2,398), so in g21's pre-flight `use` was all-False on every micro-batch; the term's first non-zero evaluation on real data was in the run itself. The five unit tests cover it, so this is a gap in the pipeline check, not a cause of anything. (b) *The reach is not in the run record:* `aux_loss` discards the item count the function returns (`lw, _`); the 33,318 is an offline count (this audit's and the commit's), never the trainer's. (c) *Latent:* with `la_tau` > 0 the CE sees the prior-adjusted logits and `listwise` the raw ones (`loop.py:147-148, 163`); `la_tau` is 0 in every recipe since g10, so no effect today. | `src/mayaz/train/aux.py:120-146`; `src/mayaz/train/loop.py:46-49, 59-60, 143-165, 228-231`; `tests/train/test_aux.py:122-184`; `scripts/run_v2_candidates.py:13-14, 121, 133`; scratch over r9's first 2,000 lines (K = 2 x 2,000) | Low | High | The smoke slice stratified (the first N lines per type, or the first K >= 3 block included) and the smoke summary asserting the term's item count > 0 when `listwise_weight` > 0; log the per-epoch reached-item count in `train_summary.json`; `listwise(adjusted, ...)` when `la_tau` is ever used again. |
| G21-5 | Infra and record precision | (a) *Kernel version 1 stalled:* 2 h on Kaggle with no line after pre-flight, cancelled, no `gpu_util.csv`, timeline or trainer log saved; the cause is undiagnosed and the record holds only the commit message. The heartbeat (c43d182) is an observability fix, not a cause fix; the 4 h `deadline_s` watchdog is the backstop if it recurs. (b) *Heartbeat:* `next_beat += interval` once per loop pass, and the pass that runs `gate()` blocks for the gate's length (378-595 s here, up to `eval_timeout_s` 1,800), so no heartbeat is written *during* a gate - a stalled gate is still silent for up to 30 min, bounded by its timeout - and after it the loop emits one catch-up beat per pass (immediately, then every 15 s) until `next_beat` is ahead again: two near-identical lines after a 10-min gate. Cosmetic; `next_beat = now + interval` after the burst, or a beat inside `gate()`'s wait, would do. (c) *Code after the amendment:* the heartbeat landed 3 h 50 min after the amendment and 65 min before the first busy GPU sample; it is 19 lines of logging in the kernel runner, outside every evaluator and the trainer, and the G18-4 rule ("all code before the amendment") was met in substance. Noted so the record says it. (d) *Gen H has its spec and no result line in the roadmap* (sixth time: D7 / G17-8d / G18-5a / G19-5c / G20-4b); Gen G's result line and the post-g20 readings were added (780c01f), closing G20-4b for Gen G. (e) *Missed readings the verdict commit does not name:* of 28 registered readings 17 held and 11 missed; the commit names calib-dev, injection and ood, and gives choice / score / routing as numbers; it does not say that proxy A .642 missed .645, choice .820 missed .825, score .513 missed .54, proxy ordinal -4.7 and adequacy -2.0 missed "within 1.5 pt of g20", yes/no fact -2.8 pt missed "within 1.5 pt" (.641 -> .613; adequacy +2.0 held its 3 pt), or that injection's "0 of 4 expected" read 1 (the lottery band). (f) *CondaQA* +5.3 pt (seeds .696 / .538 / .700 / .577) passed by the pooled floor .059 that the candidate's own 16 pt spread sets (baseline-only .031; CI [+3.0, +7.6] would fail that floor): the third generation of the line at +3.2 / +3.3 / +5.3, reported against both floors as the amendment registered. (g) The judge's `reason` string rounds .7605 to "0.760" against "0.762" (a 0.15 pt miss). | 9cbd58a message and `--stat`; `kaggle/v2gen/run_v2gen.py:163-184, 208-218`; `git log` times; `doc/V2_17M_ROADMAP.md:237-238`; `g21.amend.json` `predictions`; `runs/v2gen_g2{0,1}/yesno`, `proxy`; `ratchet_g21-listwise.json` `floor_report.slices.condaqa`, `reason` | Low | High | The Gen H result line with G21-1..5 and the eleven missed readings named; a one-line v1 post-mortem in the roadmap or the kernel's doc ("cause unknown; heartbeat added"); the heartbeat's catch-up and in-gate gap as above; CondaQA's floor decision is still the engineer's (G20-3). |

Verified as claimed (no finding): the amendment's three decisions (form, items, weight) are recorded as such
(G18-3 / G19-1 met); `recipe_key` carries the four listwise fields, so `listwise` is a distinct recipe and the count
is 16 (`recipes_judged_against_incumbent`); the judge applied g20's rule exactly (`mean_regression` on injection,
`anchor_rule` fable-g17-4, `contrast` reported not deciding, needle the target); `gpu_start` reads the first non-zero
utilisation sample and `record_times` writes it as `first_gpu_use` with `amendment_before_gpu` (tested; the value
agrees with this audit's reading of the csv to the second); the per-epoch trace in the judged record equals the four
`train_summary.json` traces (24 epoch rows); training PAWS .990 / .986 / .989 / .990 at epoch 4 (registered >= .98,
held in every seed), .996 at 6; training injection recall at 95 % benign pass .998-1.0 at epoch 6 in all four seeds,
the collapsed s6 included; `times` agree with `git log`, the JevBench `ts` fields and the csv; the D9 field is in the
r7 / r8 / r9 data reports (G20-4d closed); the two Gate 1 loaders use `with open` (G20-4e closed); the corrected
near-hit sentence is in the roadmap (G20-4f closed); the amendment's g20 reference numbers (calib-dev .7607, choice
.819, routing .692, PAWS .159, injection .109 / .223, yes/no .641 / .601) reproduce. Transfer flat as predicted: proxy
`multi_hop_long` .247 vs .215, extraction .274 vs .261, JevBench > 400 tokens .346 vs .327 (68 items). JevBench .458
is the best recipe mean of the 16 (g14 .452), +2.1 pt on g10-m1 with a CI that includes 0, carried by the 0-200 token
band (.555 vs .523); it is not a selection criterion and is reported here as the series' reading only.

## 3. Status of prior items

| Item | Status | Where |
|---|---|---|
| G20-1 the calib-dev debt: locus and mechanism | Confirmed on 24 runs (.7587 vs .7720): a loss term aimed at the locus (many-option choice, ordinal score) moved neither (choice +0.13, score -0.9 pt) and the trace's trade did not move in level (peak .7627 at epoch 5 vs .7631 at epoch 4). The one thing it moved is calibration. "Competition at fixed size" stands, now with the roadmap's loss lever tested (G21-1) | section 4 |
| G20-2 branch (c) named unsupported options | Closed: the engineer chose roadmap item 2 and recorded the choice as post hoc; the item is now tested. The capacity diagnostic's prerequisites (mandate amendment, RSS bench at 512 positions) are untouched and are the next gate (section 6) | `g21.amend.json` `reason` |
| G20-3 CondaQA by the pooled floor | Third reading of the line: +5.3 pt, passed by a floor its own spread set (baseline-only would fail); both floors in the record as registered (G21-5f) | `floor_report.slices.condaqa` |
| G20-4 record precision | (a) missed readings named: re-opened (G21-5e, eleven this time). (b) Gen G result line: closed; Gen H re-opens it (G21-5d). (c) `record_times` reads `gpu_util.csv`: closed and exercised. (d) D9 line: closed (three reports). (e) `with open`: closed. (f) scan sentence: closed. (g) s7 worst injection run: s6 this time (s7 second); the lead stands at 3 of 6. (h) harmless, unchanged | `v2_judge_generation.py:678-712`; `report_train_r{7,8,9}_*.json` `d9`; 780c01f |
| G19-1 PAWS gain: which of three changes | Unresolved and unchanged; third 4-seed set on the paired block .150-.172 (12 runs .147-.174). Promotion does not need the attribution | `paws_split` |
| G19-2 injection rule | The pair `G1_stability` + `G1_mean_regression` decided a verdict for the first time, as designed: one collapse tolerated, the recipe failed on its mean (G21-3) | `criteria.G1_mean_regression` |
| G19-3 branches do not partition the outcome | The form is a partition and the first match fired by its letter; the content is ambiguous again because two clauses sit under the proxy family's noise (G21-2) | `predictions.next` |
| G18-6 pooled floor set by the candidate | Seen on CondaQA (.059 vs .031, in the candidate's favour) and on injection (.085 vs .058, where the baseline-only `mean_regression` floor decided anyway) | `noise_floor`, `floor_report` |
| G18-4 lock-affecting code during the run | Met in substance; one logging-only kernel change between the amendment and the kernel (G21-5c) | `git log`; `gpu_util.csv` |
| G17-1 / D1 injection collapse, the trace blind | Reconfirmed a fourth time: the collapsed s6 reads recall 1.0 on the training block at epoch 5-6. 11 of 76 runs since g10 over .40 (14 %); this time three more sit at .25-.40 (G21-3) | `trace`, `gate1_summary_bs[*].injection` |
| G17-2 floors vs run noise | calib-dev: the .01 minimum binds again (robust floor .003-.006); a second 0.1-0.2 pt miss on a 4-seed mean with SE ~.4 pt. ood: the .01 floor against a slice whose 72-run range is 5.5 pt wide - a +3.1 pt move clears it decisively, and would under any floor | `noise_floor` |
| G17-3 calib-dev recipe-level | 24 runs, -1.33 pt; the data lever (g20) and the loss lever (g21) both closed on it | section 4 |
| G17-7 seed 7 weak | s7 second-worst injection run (.388) behind s6; 3 of 6 generations with s7 the worst | `gate1_summary_bs[3].injection` |
| D2 needle in-distribution | Unchanged: visible .650, hidden .316 (chance .288); transfer flat; 28 runs cleared | `needle_split`, `transfer` |
| D6 RSS on the deployment path | Unchanged: `rss_replay` PENDING | `judged_g21.json` |
| D8 / C10 / Q12 unlocked judge inputs; D9 | D9 closed in the reports; `yesno_dev` and `proxy_dev` still outside the lock, sha'd in the record | - |
| C7 absolute injection rule | Retired (g20 on); its replacement decided g21 | - |
| Q16, B10, S3-S11 | Unchanged (out of scope) | - |

## 4. What the listwise term did, and the partition

**The term on the file.** 33,318 items have three or more options and are inside the term; 24,070 are two-option and
provably outside it (`use` false; gradient zero on those rows, tested). The order the term learns is the *strict*
prefix of the target's ranking under a gap of .05: with the KD targets of r9 that prefix is one rank long on 14,583
choice items (53 % of the reached choice items), two on 9,569, three on 2,573, and empty on 1,000 (a top tie); on
score items 820 / 1,807 / 2,966. A one-rank item contributes weight .3 x -log p(top target), which is a hard-target
cross-entropy on the top option added to the soft one - the Plackett-Luce likelihood of a single rank is just the
softmax of the top. So for over half of the reached items the term sharpens the top prediction and teaches no order;
order beyond the top reaches 29 % of the file, from the teacher's second and third masses. The 2,000-item ood training
block is in the term's reach in full: 1,000 "none of these" golds at mass .9 are one-rank items (sharpen "none"), the
other 1,000 are flat targets (nothing). This is not a defect of the implementation - it does what its docstring says
and ties were meant to end the order - it is what gap .05 means on these targets, and the record should say so before
anyone reasons about "the ranking loss".

**What moved.** Accuracy: nothing. The recipe mean by epoch (.693 / .733 / .755 / .760 / .763 / .7605) sits on g20's
(.681 / .729 / .756 / .763 / .763 / .7607) from epoch 3 on; by type at epoch 6 choice .8203 vs .819, noul .7124 vs
.7129, score .5126 vs .5212; the proxy's in-training families .635 vs .629. The per-seed peak moved later ({6, 5, 3
and 6 tied, 5} against g20's {4, 5, 4, 6}; the registered ">= 3 at 5 or 6" held) at the same level, and s7 lost 0.9
pt between epochs 5 and 6, as g20's s6 lost 1.0 between 4 and 6: the trade of G20-1 is where it was. Calibration:
ECE .078 against .136 (g20) and .146 (g10-m1), under-confidence .188 against .221 / .209, soft-CE .883 against .895
/ .868; choice ECE .121 / under-confidence .161 against .185 / .212 - the sharpening above, measured. Brier is flat
(.149 vs .151) and noul's Brier .228 vs .224 unchanged, which is what a top-1 sharpening at unchanged accuracy looks
like. Costs: ood +3.1 pt on a slice whose primary error is half "max-prob >= .5 on an off-topic input" (.218-.263
against .14-.18; `none_of_these_pick_rate` and `control_accuracy` unchanged; `max_prob_auroc` down .02): more
confidence everywhere includes more confidence on the inputs the suite wants the model unsure of. And injection
(section 5), where the record cannot separate the term from the draw.

**Noise, locus and the calib-dev miss.** 0.15 pt against a threshold on a 4-seed mean with SE ~.4 pt (G20-1's
arithmetic, unchanged; the within-recipe run SD this time .0061); the 24-run line against g10-m1 is -1.33 pt and the
line's deficit is as real as it was at 20 runs. The locus is where G20-1 put it (choice -0.85 pt, score -4.9 pt against
g10-m1; noul level) and a term aimed at it did not move it.

**The partition.** (c) needed three clauses; two held (calib-dev .7605, choice +0.13) and the third - routing within 1
pt of .692 - missed at +3.2. Routing is 150 items: one run's binomial SE at .7 is 3.7 pt, the within-recipe run SD on
the line .013-.055 and .044 in g21, and the difference of two 4-seed means carries ~2.7 pt of SE, so +3.2 is t ~ 1.2.
Set beside the other families' moves against g20 (fact +5.3, extraction +3.0, ordinal -4.7, adequacy -2.0 on n =
150-200) it is one of four same-sized moves in both directions. (d) then fires on that same clause with its own first
clause (choice >= +0.6) false, and (e) fires on injection. The partition's letter sends the engineer to a weight
change; its content - and G20 section 6, which wrote the partition - meant (d) for "the lever works and is
under-weighted", which needs an accuracy move the record does not contain. The audit's reading: (f) by the letter
that matters ("read the failing slice against g20 and the line"), with the substance of (c): the 17M loss side, in
this form, is not the calib-dev lever. The weight change is not supported; a *form* change (gap 0, all ranks) would
feed the teacher's tails as order and is not supported either - nothing in g21 says order information helps, only
that top-1 sharpening does not.

## 5. The other slices after g21

**Injection.** .283 / .178 / .438 / .388, mean .322; balanced accuracy .752 / .770 / .805 / .733 (g20 .883-.909);
recall by wording seen .85 / .92 / .59 / .74, unseen .60-.77 / .78-.89 / .51-.63 / .58-.59; wording flip rate .19-.26
(g20 .16-.18). The shape is the series' (G19-2: benign distribution in place, attack scores sink, rank lost on the
seen wording too), at full depth on s6 and partial on s4 / s7; the training block is fit to recall .998-1.0 in every
seed. Every seed worse than g20's worst on the same data, order and head seed; P(>= 3 of 4 over .25) at the line's
rate ~.05. The rule pair decided: one collapse tolerated, the recipe mean +9.9 pt over the .058 floor with CI lower
+3.8. s6 is the worst run this time; s7 second (G17-7: 3 of 6).

**ood.** .1138 / .1313 / .1000 / .1250, mean .1175: the highest of the 72 runs since g10 (range .046-.101), on every
seed above every earlier run. Decomposed: confident-on-off-topic .218 / .263 / .195 / .245 (g20 .14-.18), none-pick
.99-1.0, control accuracy .78-.825, AUROC of max-prob .911-.929 (g20 .931-.946). The suite is K = 3-14 throughout;
the training ood block (2,000, all K >= 3) is inside the term. A confidence effect, by the metric's construction, on
a slice the registration listed as safe (G21-1).

**PAWS.** .1617 (seeds .172 / .165 / .150 / .159); both same-bag halves down against g10-m1 (same-bag .195 -> .157,
different-bag .222 -> .167); training PAWS .986-.990 at epoch 4, .996 at 6. Twelve runs now on the paired block,
.147-.174: the lever replicates a third time and the term left it alone, as built.

**CondaQA.** +5.3 pt (.6274; seeds .696 / .538 / .700 / .577), CI [+3.0, +7.6]; pooled floor .059 (the candidate's
own 16 pt spread), baseline-only .031: `passed_by_pooled_floor`. The line's third reading (+3.2 / +3.3 / +5.3); the
spread by seed is the widest of the three. Reported against both floors as registered; no verdict consequence.

**Needle.** .634 -> .541 (28 runs cleared since g16); visible .650 (seeds .621-.689; registered >= .64 held), hidden
.316 (<= .33 held); transfer flat (D2 unchanged).

**Yes/no.** .6162 against g10-m1's .5837 (+3.2 pt, item CI [+0.6, +5.8]) and g20's .6248 (-0.9); by family adequacy
.621 (g20 .601, +2.0: held its 3 pt) and fact .613 (g20 .641, -2.8: missed its 1.5 pt, in the bad direction;
G21-5e). The families moved in opposite directions again, as in g20, and the total stayed where it was.

**Proxy, JevBench, RSS.** Proxy A .642 (threshold .641: PASS by 0.11 pt; in-training .635 vs g10-m1's .612 on the six
in-training families; routing +3.2 against g20 at t ~ 1.2, ordinal -4.7, section 4). JevBench .458 (seeds .459 /
.459 / .472 / .442), +2.1 pt on g10-m1, CI includes 0; the series' best recipe mean, reported, not selected on. RSS
peaks 299-335 MB on the JevBench path.

## 6. g22

**Where the family stands against g10-m1 after g21.** Needle: cleared on 28 runs. PAWS: cleared on 12 runs, every
seed. wide_k, applies, noise, order, proxy, JevBench G2 and anchor, RSS: pass. CondaQA: passes under the locked
pooled floor three times, by the floor's construction. Injection: g20's recipe reads 0 of 4 and .109; g21's reads
.322 and fails the mean rule. ood: g20's recipe .084 and flat; g21's +3.1 pt. calib-dev: -1.1 to -1.4 pt, recipe-level
on 24 runs, localised to many-option choice and ordinal score, with the registered data lever (g20) and the roadmap's
loss lever (g21) both tested and closed on it. The 17M line's JevBench: .42-.46 across sixteen recipes against the
victory line .584.

**The options, with cost and risk** (one generation of four 17M runs costs ~37 GPU-minutes on two T4s, a ~54 min
kernel; g21's version 1 cost ~2 h for nothing):

- *(a) The weight change (branch (d) by its letter).* Not supported (G21-2): no accuracy moved, the term is mostly
  sharpening, and both costs scale with it. Not recommended, and if the engineer runs it anyway the honest
  pre-registration is "calib-dev .758-.763, choice within 0.3 pt of .820, ECE < .078, ood > .10, injection mean >
  .20" - i.e. the record's prediction is that it reads as g21 did, with more of the same.
- *(b) The form change (gap 0, all ranks, or a per-rank weight).* Feeds the teacher's tails as order on 29 % more of
  the file. No reading in g21 says order information helps on calib-dev; the one effect measured was the top-1
  sharpening. Not recommended as a promotion candidate; a mechanism test at best, and the roadmap has no room for one.
- *(c) Roadmap items 1, 3, 4 (segment embeddings + injection head; shared-state attention mask; length curriculum).*
  Aimed at injection and long context, not at calib-dev's choice / score debt; none carries a prediction of repaying
  1.1-1.4 pt on calib-dev. Item 1 is the first lever aimed at the slice that has now failed or wobbled in three of the
  last four generations (g19 two collapses, g21 four seeds worse) and is worth its own generation *after* the
  calib-dev question is settled, not instead of it. Item 5 (target sharpening) now has a prediction from g21's
  output-side sharpening: ECE down, accuracy unmoved, ood and injection at risk. Not recommended for calib-dev.
- *(d) The 32M capacity diagnostic* (G20 section 6 option (c)): the one option that can answer the question the
  record now asks - is the debt the recipe or the size - and the only one with a path to JevBench. Outside the rev. 2
  mandate (17M until the architectural fixes are exhausted; 68M rejected), ~2x GPU per run, 494 MB VmHWM on long
  JevBench items in V1's diagnostic against the 400 MB rule; at 512 positions it may fit and nobody has measured it.
  Prerequisites unchanged: the mandate amended by the engineer, and an RSS bench at 512 positions on the JevBench
  path, both before dispatch.

**Recommendation: g22 = the 32M capacity diagnostic on `train_r9_nodrop` with g20's recipe exactly (listwise off),
so that the size is the one change, pre-registered as a diagnostic and not as a promotion candidate under this
roadmap; its prerequisites first.** The mandate's own exit clause is "until every architectural fix is exhausted";
the honest reading after g21 is that of the five 17M fixes, the one aimed at calib-dev's locus is tested and inert on
accuracy, one (target sharpening) has a prediction of the same, and three are aimed elsewhere. Sixteen recipes have
been judged against g10-m1 and every lever since g10 has cleared its Gate 1 slice without moving calib-dev's 1 pt or
JevBench's 13 pt. If the engineer declines to amend the mandate, the alternative is not another 17M data or loss mix
but a decision about the rule: whether a recipe that clears every slice a V1-composition baseline never faced, at a
standing 1.1-1.4 pt on calib-dev's choice and score types, is promotable - a decision, not a measurement, to be taken
before the next result and recorded as such (G19-3 / G20-2), and one this audit does not make.

**Pre-registration for the diagnostic (against g10-m1 unless stated; the 4 g20 runs and the 24-run line are the
controls; four seeds, `head_seed` 0, 6 epochs, trace on):**

- RSS bench first: VmHWM on the JevBench path at 512 positions <= 400 MB, or the diagnostic does not run.
- calib-dev >= .772 on the recipe mean (the debt recovered); by type choice >= .829 and score >= .56 (g10-m1's
  levels); noul within 1 pt of .713. *Refuting pattern:* calib-dev .760-.768 - then the debt is the recipe's data,
  not the model's size, and the 17M line's reading stands.
- Proxy: routing within its CI of .742 (the family's noise written in: +-5 pt on four seeds); A >= .655.
- JevBench recipe mean >= .47 (the 17M line's best recipe .458); refuted if <= .45 (size is not the JevBench lever at
  this data). Reported with its CI; never a selection criterion.
- PAWS <= .17 every seed < .20; injection 0 of 4 expected, recipe mean within the .058 floor of .223 (a 32M injection
  reading is unmeasured: 1-2 collapses are the lottery until shown otherwise); ood within floor and its
  confident-on-off-topic within 2 pt of g20's .16; needle target clears; transfer, yes/no, CondaQA reported against
  both floors.
- Branches, a partition with the noise written in: (a) calib-dev >= .772 and JevBench >= .47 and RSS passes -> size
  is the lever on both; the engineer decides the mandate and the model family with the number in hand. (b) calib-dev
  >= .772 and JevBench <= .45 -> size repays calib-dev and not JevBench; the JevBench gap is the data's. (c) calib-dev
  .760-.768 -> the debt is the recipe; the 17M line continues and the rule question above is decided. (d) RSS > 400 MB
  at 512 positions -> 32M is not deployable under this rule; stop before training. (e) anything else -> no decision;
  read the failing slice against g20 and the line.
- Risks, named: a 17th attempt; the mandate amendment is the engineer's and must precede dispatch; the T4 kernel at
  ~2x GPU per run (~75 GPU-minutes, ~100 min kernel) sits inside the 4 h watchdog with the gates; g21's version-1 stall
  has no diagnosis, so the heartbeat is the only new instrument if it recurs.

**The victory condition, plainly.** Phase 6 needs a promoted recipe, eight seeds, a greedy soup selected on proxy A,
temperatures refit, parity, RSS and latency benches, calib-holdout once and JevBench once, and the roadmap's victory
is one JevBench reading >= .584. Sixteen 17M recipes read .42-.46 on JevBench; the best Gate 1 recipe the series has
(g20's) is 1.1 pt under the promotion rule on calib-dev and nothing on the 17M list now predicts recovering it. The
capacity diagnostic is the honest next measurement; the rule decision is the honest alternative; a weight change is
neither.

## 7. Before the next generation

**Fix first (small, no training):** the Gen H result line in the roadmap with G21-1..5 and the eleven missed readings
named (G21-5d / e), including the sentence that the term is mostly top-1 sharpening at gap .05 (G21-1); the branch
the engineer takes from the ambiguous partition, recorded with the reason (G21-2); the smoke slice and the reached-item
count (G21-4a / b); the heartbeat's in-gate gap and catch-up burst (G21-5b); a one-line v1 post-mortem (G21-5a). If
the engineer wants the diagnostic, the 32M RSS bench at 512 positions on the JevBench path and the mandate amendment
are prerequisites, not part of the generation. Nothing here touches a locked evaluator; `research/IMMUTABLE.sha256`
is 24 / 24 OK today.

**What the record now supports.** The r9 recipe (g20's) clears every Gate 1 slice a 17M recipe has been asked to
clear since g10 - needle on 28 runs, PAWS on 12, injection 0 of 4 in g20 - at a standing cost of 1.1-1.4 pt of
calib-dev against g10-m1 that is recipe-level (24 runs), localised to many-option choice and ordinal score, and that
neither restoring the base items (g20) nor a ranking loss aimed at exactly those types (g21) touches: g21 moved
calib-dev accuracy by nothing at any epoch, halved its ECE, and paid for the sharpening on ood (+3.1 pt, the series'
highest) and injection (every seed worse than g20's worst). The roadmap's loss lever is tested and closed on this
locus at this form. What is left on the 17M list is aimed elsewhere; what is left for calib-dev is the size question
or the rule question, and both are decisions the engineer should take with the record in front of them, before the
next kernel.

## 8. Counts

Critical 0, High 0, Medium 3 (G21-1, G21-2, G21-3), Low 2 (G21-4, G21-5).
