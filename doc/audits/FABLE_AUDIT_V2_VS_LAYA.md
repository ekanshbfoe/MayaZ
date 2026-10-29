# Fable audit: the V2 17M champion vs Laya evaluation

Independent, read-only audit, 2026-10-29, of `f5f64fe..18e5538` (6 commits, 10 files: the Laya predictor, the
MayaZ item predictor, the report script, the Kaggle runner and stager, two test files, the write-up
`doc/eval/V2_VS_LAYA.md` and its record `doc/runs/v2_vs_laya.json`) on `v2-research`, against the earlier audits
(`FABLE_AUDIT_G21.md`, `FABLE_AUDIT_G20.md`, D6 / D8 of `FABLE_AUDIT_G16.md`) and `doc/V2_17M_ROADMAP.md` rev. 2. HEAD
was 18e5538 throughout. "Verified" = read at the cited line or produced by the cited command on this box (`.venv`,
`nice -n 15`, `python -I`, no GPU, no Kaggle, no downloads, no model inference). What was read: the report JSON
(both copies), the five kernel logs in the scratchpad, Laya's JevBench `results.jsonl` / `ledger.jsonl` / `run.log` /
`memory.json`, the published Laya per-task file, the two MayaZ JevBench C run folders, the stored g20 proxy / yes-no /
ratchet records, the nine Gate 1 suites for option counts, keys, description emptiness and the `group` field only,
the r9 data report for its block table, and the Laya 1-thread latency sample for its `ms` / `tokens` / `set` fields
only. Aggregates only; no item text, per-item prediction or address appears here. The sealed halves were not
opened; the diagnose halves and calib-dev are on Kaggle and were not read; calib-holdout was not opened.

Engineer decisions taken as given (2026-10-29): g20-nodrop-s5 as "V2 champion" and s4 as shadow, crowned by an
Opus / Sonnet / Haiku debate and not by the roadmap's promotion rule (g20 missed it by 0.12 pt on calib-dev, G20-1 /
G21); Laya 0.3.3 at revision 7b928d8 as the comparator, through its own `predict` API, fp16 on T4 for the accuracy
sweep and CPU fp32 for JevBench; a temperature refit on calib-dev for every model; an evaluation-only exercise with
no bearing on promotion. All taken as given, one consequence recorded (VL-4).

## 1. Verdict

**PASS on the measurement; the write-up carries one false claim and three mislabels that must be corrected before
it is cited.** Every number in the three result tables, the efficiency table and the readings of
`doc/eval/V2_VS_LAYA.md` reproduces from `doc/runs/v2_vs_laya.json` to the printed precision (section 4 lists them),
the JSON on disk equals the Kaggle report kernel's output plus three hand-appended blocks (`jevbench_public_231`,
`efficiency`, `parity`), and the hand-appended JevBench block reproduces from the local run files: Laya .5844 =
135 / 231, by file .694 / .958 / .351, the published per-task file's c / w flags agree on 231 / 231; s5 .4199 and s4
.4069 from their C-run `results.jsonl`, McNemar 66 / 28 (p 1.1e-4) and 68 / 27 (p 3.1e-5) exact. The statistics
are what they say: `delta_acc` is MayaZ minus Laya, `mcnemar.a_only` is Laya-right-only, the Gate 1
`paired_bootstrap` delta is B minus A with A = Laya (negative = MayaZ better, `gate1.py:171`), the set bootstrap
resamples the sets' own `group` ids (pressure uid, CondaQA passage, ContractNLI premise hash, prompt-injections
index, PAWS row; `benchmarks.py:44-138`). Predictions are keyed by `(set, id)` with a duplicate check in
`load_preds`, a per-set "predicted twice" check in `subset` and a completeness check per set and model
(`v2_vs_laya_report.py:49-72`, tested); the item total 32,846 is exactly the sum of the sets (Gate 1 10,407, diagnose
17,066, proxy 1,500, yes/no 1,335, calib-dev 1,315, calib-holdout 1,223) and each model's four shards sum to it
(8,340 + 8,081 + 8,339 + 8,086). The parity claims hold: s5's nine Gate 1 errors equal `ratchet_g20-nodrop.json`
`gate1_summary_bs[1]` and s4's equal `[0]` to four decimals; proxy .6214 / .5356 and .6286 / .5460 and yes/no
accuracy .6584 / .6449 equal the stored g20 files. `sha256sum -c research/IMMUTABLE.sha256` 24 / 24 OK; the diff
touches none of `research/IMMUTABLE.sha256`, `scripts/ratchet.py`, `src/mayaz/eval`, `src/mayaz/proxy.py`,
`data/gate1`; `ruff` clean on the 7 Python files; 13 / 13 tests pass; no trailer on any commit. Every reader calls
`assert_not_sealed`; the pressure set appears as aggregates with gazelle93 credited; the JevBench label is in the
JSON, the write-up and both summaries; no training happened.

What does not hold. (i) "As shipped, MayaZ has the lower ECE on 7 of 9 sets" is false: s5 has the lower shipped ECE
on 4 of 9 (fast-decisions, pressure, prompt-injections, calib-holdout) and Laya on 5 (CondaQA, ContractNLI, PAWS,
yes/no, proxy); s4 reads the same 4 of 9; no metric in the record (refit ECE 5 of 9, NLL 4 of 9, Brier 2 of 9)
gives seven (VL-1). (ii) "Neutral ground (neither model trained on these)" is wrong for two of its seven rows: the
PAWS diagnose half is PAWS-Wiki `labeled_final` test and r9 carries a 3,176-item PAWS block from `labeled_final`
train; the prompt-injections set is deepset's test split and r9's 2,180-item injection block comes from deepset's
train split (VL-2). (iii) Laya's 1,068 unanswerable items were scored as wrong, not "at chance" as the write-up,
the docstring and the f5f64fe message say; the 94 of them outside pressure (the two 128-option wide_k cells, whole)
are not stated (VL-3). (iv) The roadmap's one-time calib-holdout reading (Phase 6 step 7) has been spent on two
unpromoted seeds that tie at .7637 while their choice "stays open" (VL-4). The remaining findings are the option-text
asymmetry in the Laya mapping on the empty-description suites (VL-5), the efficiency table's provenance (VL-6) and
record precision (VL-7).

The reading the record supports is the write-up's, with those corrections: Laya is the stronger model on JevBench
(.584 vs .420, the victory line unmet), on the sets neither model trained on (fast-decisions −11.0, pressure −6.1,
ContractNLI −3.9, CondaQA −2.0) and on the two training-adjacent ones (PAWS −8.9 on a dataset MayaZ trained on,
prompt-injections +6.1 at n = 98); MayaZ is permutation-invariant where Laya flips 28 %, holds "none of these" at
.086 vs .372, reaches 128 options where Laya 0.3.3 overflows, and is the only one of the two that fits the box.

## 2. Findings

| ID | Area | Finding | Evidence | Sev. | Conf. | Proposed fix |
|---|---|---|---|---|---|---|
| VL-1 | A false calibration claim | "As shipped, MayaZ has the lower ECE on 7 of 9 sets." Shipped ECE, Laya / s5: CondaQA .189 / .247, ContractNLI .113 / .258, fast-decisions .205 / .150, PAWS .027 / .059, pressure .179 / .070, prompt-injections .300 / .133, calib-holdout .163 / .037, yes/no .018 / .037, proxy .094 / .183. s5 lower on 4, Laya on 5; s4 (.229 / .164 / .161 / .067 / .098 / .129 / .034 / .025 / .173) also 4 of 9. After the refit s5 is lower on 5 (PAWS, pressure by .0015, prompt-injections, calib-holdout, yes/no). NLL as shipped 4 of 9, Brier 2 of 9. No reading of the record gives seven. The sentence anchors the write-up's calibration paragraph and the commit's "MayaZ leads structure". | `v2_vs_laya.json` `sets.*.models.*.calibration_shipped.ece`, `calibration_refit.ece`, `brier`, `nll`; `V2_VS_LAYA.md:64` | High | High | Replace with "4 of 9 as shipped (fast-decisions, pressure, prompt-injections, calib-holdout); Laya lower on the two noul-only sets, CondaQA, ContractNLI and proxy" and put the nine pairs in the table. The honest calibration sentence is about *where* each model is over-confident (VL-7a), not a count. |
| VL-2 | "Neutral ground" mislabels two sets MayaZ trained on | The neutral table says "neither model trained on these". r9 (`train_r9_nodrop`, the champion's file) carries by block: base 40,752, paws 3,176, injection 2,180, ood 2,000, wanli 2,000, needle 2,500, noise 1,980, helpsteer2 1,800, applies 1,000. The PAWS block is PAWS-Wiki `labeled_final` *train* minimal pairs (`build_paws_pairs.py:1-12`); the PAWS diagnose half is `labeled_final/test` (`v2diag_ingest.py:28-29`). The injection block is built from `deepset/prompt-injections` *train* (`sources.py:127`) plus `jailbreak`; the prompt-injections diagnose set is deepset's *test* split (`benchmarks.py:135`). Same dataset, other split, on 2 of the 7 rows (3,979 + 98 items); PAWS −8.9 pt is then a loss on MayaZ's own training source, and prompt-injections +6.1 (CI −9.2 .. +20.4) a non-result on it. CondaQA, ContractNLI, fast-decisions and pressure are not training sources (the Gate 1 CondaQA suite is from dev, not in r9). Laya's training data is undisclosed, so "neither model" is an assumption on its side for every row. The caveats name the Gate 1 suites' sources but not these two. | `report_train_r9_nodrop.json` `by_block`; `scripts/build_paws_pairs.py`; `src/mayaz/data/sources.py:127-129`; `scripts/v2diag_ingest.py:27-35`; `src/mayaz/diag/benchmarks.py:60-63, 135-138`; `V2_VS_LAYA.md:26, 78, 92` | Medium | High | Split the table: "not in MayaZ's training sources (Laya's undisclosed)": JevBench, fast-decisions, pressure, ContractNLI, CondaQA; "MayaZ-trained source, held-out split": PAWS, prompt-injections. Reading 1's "wins 4 of the 6 neutral diagnose sets" becomes "4 of 4 not-in-training diagnose sets, and PAWS". |
| VL-3 | Unanswerable items: scored as wrong, described as chance; 94 undisclosed | `correct()` returns 0 for any row carrying `error` (`v2_vs_laya_report.py:75-76`, test `test_errors_never_count_as_correct`), `calibration()` likewise (`:118`), and the locked `summarize` sees `choice: None` (wrong on every slice metric). The predictor writes uniform probabilities with `choice: None` and its docstring, the f5f64fe message and `V2_VS_LAYA.md:39` all say "scores at chance". Count: 251 + 263 + 287 + 267 = 1,068 across the four Laya shards; 974 in pressure (by construction in its long option lists, i.e. its 21+ bucket of 2,922 items where Laya reads .390, which would be .585 on the 1,948 answered if every overflow sits there; the per-bucket error split is not in the record) and 94 in wide_k: the `near128` and `random128` cells whole (47 each, accuracy 0.0, ECE 1 / 128 = .0078); calib-dev none (1,068 − 974 − 94). Effect of the wording: chance credit on pressure would add at most 974 / 21 / 5,844 = +0.8 pt to Laya's .618 (K >= 21 there), so the conclusion stands either way, and the choice made is the conservative one *against* the stronger model. The write-up gives the 974 and says wide_k "overflows" without the 94, and the per-set `errors` field is not surfaced. On wide_k, Laya's error .429 decomposes into .286 on the eight answered cells and 1.0 on the two it cannot take. | `scripts/laya_predict.py:1-16, 76-86`; `scripts/v2_vs_laya_report.py:75-76, 114-119`; `tests/eval/test_v2_vs_laya_report.py:26-30`; gpu-a / gpu-b logs `done {...}`; `sets["diagnose/pressure"].models.laya.errors`, `by_bucket`; `gate1.summary.laya.wide_k.accuracy_by_cell`, `ece_by_cell` | Medium | High | Say "scored as wrong (choice withheld), the stricter of the two readings; chance credit would move pressure by <= +0.8 pt" in the write-up, the docstring and the next commit message; add the 94 and the per-set `errors` to the write-up; give wide_k's .286 / 1.0 split beside the .429. |
| VL-4 | calib-holdout, the roadmap's one-time reading, is spent | Phase 6 step 7 is "Open calib-holdout once" after the soup, the refit, parity and the benches (roadmap `:255`). This evaluation opened it for s5, s4 and Laya, and a 161-item shard of it a second time for Laya's 1-thread latency sample (`run_v2laya.py:148-150`), whose per-item predictions (`id`, `probs`, `choice`; no text) now sit on this box in `runs/v2laya/laya-cpu/latency/laya_cpu1.jsonl` (git-ignored). s5 and s4 tie at .7637 = 934 / 1,223 each (balanced .763 / .777; by type s5 choice .801 / noul .761 / score .577, s4 .799 / .778 / .564), and Reading 4 leaves the seed choice open with both readings in the record. Whatever Phase 6 promotes (either seed, or a soup containing them) can no longer get a first calib-holdout reading, and a seed choice that looks at these numbers is selection on the holdout. Not a rule breach (the roadmap binds Phase 6, and this is evaluation-only by the engineer's decision); a cost that the write-up's "(one-time use)" label names without drawing. | `doc/V2_17M_ROADMAP.md:248-256`; `kaggle/v2laya/run_v2laya.py:69, 148-150`; `sets.calib_holdout`; `V2_VS_LAYA.md:59, 85-88` | Medium | High | Record in the roadmap that the calib-holdout reading of 2026-10-29 is spent on g20-nodrop s4 / s5 and Laya; decide now, and write down, whether Phase 6 step 7 reads it again (and says so) or draws a fresh holdout from an untouched source; the s4-vs-s5 decision must not cite the calib-holdout column. Delete the local latency jsonl once its p50 / p95 are in the record, or keep it off calib-holdout next time (JevBench items would have done). |
| VL-5 | The Laya mapping: fair on orientation, order and levels; unequal on empty-description options | *Verified fair:* noul sends the question alone and reads P(true) (`laya_predict.py:33-45, 56-57`), the same convention JevBench's `laya_local` adapter uses (`jevbench/adapters/laya_local.py:7, 86-90`) and MayaZ's noul questions are statements (`text.py:9` "Yes, the statement holds."); no inversion shows anywhere (PAWS balanced .908, applies yes-rate .395 vs gold .5, injection recall .988). Choice criteria go as a dict in item order, so the order suite reaches Laya's real permutation sensitivity (28 % flips) and ood's "none of these" is a named key. Score levels go as a list in the item's order and come back by index; every score item was answered (0 errors on calib-holdout's 163 and proxy's 150). The `state` goes through unchanged (tested). *Unequal:* `option_desc` falls back to the raw key when the description is empty (`:30`), while MayaZ renders `humanize_label(key)` (`text.py:12-16, 24-31`: "top_up_by_bank_transfer_charge" -> "top up by bank transfer charge"). Empty descriptions are the rule on the suites the write-up calls MayaZ's structural wins: wide_k 37,345 of 37,474 choice options (keys snake_case on 1,052 of 1,054 items), order 11,585 of 12,600 (600 snake_case items), ood 13,876 of 14,872, needle 2,060 of 2,255, noise 11,361 of 13,178. Laya sees the Banking77 label twice as an identifier; MayaZ sees it as words. The size is unmeasured; Laya's own default Banking77 reading (.425, `doc/BASELINES.md:42`) against its near64 / random64 .44 / .49 here suggests small, and neither the 28 % order flips nor the 128-option overflow is a text effect. For training-format items the text already reads "name: desc", so Laya sees the key twice: harmless. | `scripts/laya_predict.py:29-45`; `src/mayaz/text.py:9-31`; scratch over `data/gate1/suites/*.jsonl` (description emptiness and key shape per option; no text read); `gate1.summary.laya`; `jevbench-src/jevbench/adapters/laya_local.py` | Medium | Medium | `option_desc` returns `option_text(type, key, description)` (or `humanize_label(key)` on an empty description), so both models read the same words; re-run Laya on wide_k, order and ood (2,854 items, minutes on a T4) and report the delta. Until then the write-up says the suites' option text differed in form. |
| VL-6 | The efficiency table: two numbers mislabeled, one comparison not like-for-like | (a) `efficiency.*.vmhwm_mb_jevbench_C` = 335.8 for *both* s5 and s4 is `ratchet_g20-nodrop.json` `criteria.rss_jevbench.vmhwm_max_mb_any`, the worst of the recipe's four seeds; the s5 C run's own `memory.json` peaks at 321.9 MB (59 samples) and s4's at 290.0 (58). Conservative, and mislabeled. (b) Laya's 1-thread p50 / p95 1,526 / 5,038 ms (write-up 1,530 / 5,041; percentile method) is on a calib-holdout shard (161 items, tokens p50 91, max 512); MayaZ's 26 / 357 ms is on the 231 JevBench items (Laya's tokens there p50 105, max 512). Different items of similar length, so the 59x is indicative; the like-for-like reading on the same JevBench items is Laya 0.939 s at *four* threads against MayaZ 0.026 s at one (36x, Laya advantaged). (c) Laya's first JevBench item took 56.6 s (a warm-up; `load()` runs before the timer, so it is inside `predict`); the 0.939 / 4.228 exclude it (all 231: 0.941 / 4.242), which the record does not say. MayaZ's first C-run item is .065 s, not a load. (d) VmHWM: Laya's is the max over the process group's per-process high-water marks at 1 s (`run_v2laya.py:151-161`), MayaZ's the server process at 0.5 s (`jevbench_run.py:11, 38`): both per-process peaks, comparable; 843 MB of fp16 weights become ~1.7 GB fp32 in RAM, so 2,950 is plausible. | `runs/v2gen_g20/jevbench/g20-nodrop-s{4,5}/mayaz-17m-C/memory.json`, `results.jsonl` `latency_s`, `ts`; `doc/runs/ratchet_g20-nodrop.json:179-185`; `runs/v2laya/laya-cpu/latency/laya_cpu1.jsonl` (`ms`, `tokens`); `runs/v2laya/laya-cpu/jevbench_laya/results.jsonl` `latency_s`; `v2_vs_laya.json` `efficiency` | Low | High | 321.9 (s5) / 290.0 (s4) with "recipe max-any 335.8" beside them; a footnote that the 1-thread latencies are on different item sets of like length and that the same-items reading is 36x with Laya at 4 threads; "first item excluded (56.6 s warm-up)". |
| VL-7 | Record precision | (a) *The refit:* Laya's clamp is hit by `global`, `choice\|6-20` and `choice\|21+` (5.0) only; `choice\|2` 1.14, `choice\|3-5` 1.17, `score\|3-5` 1.70, `noul\|2` 3.70. "Strongly overconfident on MayaZ's distribution" is true of many-option choice and noul, not of 2-5-option choice. The refit *helps* Laya on four of the six diagnose sets (pressure .179 -> .077, fast-decisions .205 -> .124, CondaQA .189 -> .155, ContractNLI .113 -> .090, prompt-injections .300 -> .211) and hurts the two noul-only sets (PAWS .027 -> .172, yes/no .018 -> .169, the noul 3.70 fit on 276 calib-dev items where Laya reads .648): "transfers badly to the neutral sets" is half of it. s5's refit .93-1.01 "confirms its shipped temperatures" as claimed; s4's `choice\|3-5` .80. (b) *The JSON on disk* is the Kaggle output plus three hand-appended blocks (diff at line 2,324); the write-up calls it "the raw record". VL-6a is where the hand entry slipped. (c) *JevBench McNemar* is item-level on 231 items that sit in groups; it reproduces (p 1.1e-4) and carries no CI, unlike every other set. (d) *yes/no:* the write-up's "balanced accuracy" .698 / .647 is the pooled noul balanced accuracy, not the series' per-family yes/no score (s5 `score_all` .649). (e) *Unverifiable here:* fp16 on the T4s (no dtype line in the logs), the revision's weights being the 2026-09-19 checkpoint, Laya's calib-dev error count (inferred 0 by subtraction). (f) The calib-holdout `(one-time use)` label and VL-4. | `temperatures_refit_on_calib_dev`; `sets.*.calibration_refit`; `diff runs/v2laya/report/report/v2_vs_laya.json doc/runs/v2_vs_laya.json`; `jevbench_public_231.*.vs_laya`; `runs/v2gen_g20/yesno/g20-nodrop-s5.json`; gpu logs | Low | High | Name the keys at the clamp; say the refit helps Laya on the many-option sets and hurts it on noul; mark the three appended blocks as hand-entered from the cited files; a group bootstrap CI on JevBench (groups are in `results.jsonl`); "pooled balanced accuracy" for yes/no. |

Verified as claimed (no finding): every reader refuses a sealed path (`split.py:30-33`, tested in both predictors)
and the Kaggle runner selects the k0 output's `diagnose/` folder only (`run_v2laya.py:69`); per-item predictions
on the diagnose halves stay in the private kernels and only the aggregate report came down (the report kernel
attaches the five prediction kernels as sources, `kaggle_stage_v2laya.py:52-55`); the label strings
(`v2_vs_laya.json` `label`, `jevbench_public_231.label`, `V2_VS_LAYA.md:3-5`) carry "Self-run on JevBench public
items, unofficial" and credit gazelle93; ContractNLI is marked private and the Phase 7 restriction is stated; the
id-hash sharding (`bucket_of`, = `v2diag_evaluate`) partitions (tested) and both models used the same four shards;
Laya's JevBench ran through JevBench's own `laya_local` adapter at its default 4 threads with the pinned sha
7625ecb, the same JevBench version as the MayaZ C runs (231 task ids identical); the s5 / s4 JevBench by-file,
the "+1.3" between seeds and Reading 4's split (s4 better on injection .080 / .165, ContractNLI .475 / .412,
pressure .583 / .556; s5 on CondaQA .422 / .389, JevBench, fast-decisions .501 / .484) all reproduce; Laya's
tournament / shortlist caveat is stated with the Banking77 reference (.425 -> .610, `BASELINES.md:42`); the
`kaggle_stage_v2gate.py` change ships the three scripts and nothing else; `PIP` pins the runtime for the report
kernel (per 95c2766, report kernel v1 died on `import onnxruntime`; the v1 log is not in the scratchpad).

## 3. Status of prior items

| Item | Status | Where |
|---|---|---|
| G21 section 6 / roadmap Phase 6 step 7: calib-holdout once | Spent on two unpromoted seeds and Laya (VL-4); the Phase 6 reading needs a decision | `sets.calib_holdout` |
| G21 "the 17M line's JevBench .42-.46 against .584" | Confirmed head-to-head on the same 231 items: .420 / .407 against .584, McNemar p 1e-4 / 3e-5. The victory condition is not met and the write-up says so | `jevbench_public_231` |
| G21-3 / G19-2 injection lottery | s5 is the seed with injection .165 (the crowned one), s4 .080; Laya .012 on the same 1,160 items. Laya's recall .988 at 95 % benign pass is the first external reading of the slice | `gate1.summary.*.injection` |
| G21-1 ood confidence | g20's s5 / s4 read confident-on-off-topic .163 / .180 against Laya's .650 and none-pick .99 / 1.0 against .905; the slice is a MayaZ property, not a 17M artefact | `gate1.summary.*.ood` |
| D6 RSS on the deployment path | Unchanged: `rss_replay` PENDING; this evaluation's 336 is the JevBench path again (VL-6a) | `ratchet_g20-nodrop.json` |
| D8 / Q12 unlocked judge inputs | Unchanged: proxy dev, yes/no dev and calib-holdout are read through the locked `proxy_score` / `selection_score` but are not in the lock | - |

## 4. The numbers, reproduced

Neutral table (`sets.*`, `jevbench_public_231`): JevBench 231, .584 / .420 / .407, −16.5, p 1.1e-4. PAWS 3,979,
.9017 / .8128 / .8085, −8.90 [−10.38, −7.61], p 3.2e-37. fast-decisions 2,407, .6115 / .5015 / .4836, −11.01
[−13.46, −8.61], p 1.3e-19. pressure 5,844, .6177 / .5563 / .5833, −6.14 [−9.34, −3.35], p 2.0e-16, Laya errors
974. ContractNLI 1,037, .4503 / .4118 / .4754, −3.86 [−8.39, +0.39], p .036. CondaQA 3,701, .4418 / .4215 / .3891,
−2.03 [−4.66, +0.60], p .071. prompt-injections 98, .6837 / .7449 / .7143, +6.12 [−9.18, +20.41], p .36. JevBench
by file: Laya .694 / .958 / .351 (72 / 48 / 111 items), s5 .444 / .708 / .279, s4 .417 / .729 / .261.

Gate 1 (`gate1.summary`, `gate1.vs_ref`, errors): wide_k .4292 / .1298 / .1137, −29.9 [−35.6, −24.2]; order
.280 / .000 / .000, −28.0 [−32.9, −22.7]; ood .3725 / .0863 / .0900, −28.6 [−33.4, −24.0]; applies .1850 / .1131 /
.1267, −7.2 [−9.7, −5.1]; needle .6292 / .5542 / .5208, −7.5 [−15.0, 0.0]; CondaQA .5850 / .5422 / .6063, −4.3
[−9.5, +0.5]; noise .1517 / .1339 / .1417, −1.8 [−4.7, +1.1]; PAWS .1227 / .1600 / .1740, +3.7 [+1.7, +5.7];
injection .0117 / .1650 / .0800, +15.3 [+7.1, +23.1]. Sign: `delta = error_b − error_a`, a = Laya.

Home turf: calib-holdout 1,223, .6582 / .7637 / .7637, +10.55 [+6.92, +14.19], p 1.3e-10 (s4 +10.55 [+6.66,
+14.14], p 1.4e-10). yes/no 1,335, balanced .6984 / .6473 / .6257, accuracy .7723 / .6584 / .6449, −11.39 [−14.61,
−8.16]. proxy 1,500: selection .6471 / .6214 / .6286, all families .6078 / .5356 / .5460, accuracy −9.80 [−12.57,
−7.09]. Efficiency: params 421,293,830 (24.8x 17M), weights 843 MB fp16, VmHWM 2,950.2 at 1 thread, 1-thread
p50 / p95 1,530 / 5,041 ms, 4-thread JevBench 0.939 / 4.228 s; MayaZ 0.026 / 0.357 s (s4 0.027 / 0.354).

Calibration, shipped ECE Laya / s5 / s4 on the nine sets: CondaQA .189 / .247 / .229; ContractNLI .113 / .258 /
.164; fast-decisions .205 / .150 / .161; PAWS .027 / .059 / .067; pressure .179 / .070 / .098; prompt-injections
.300 / .133 / .129; calib-holdout .163 / .037 / .034; yes/no .018 / .037 / .025; proxy .094 / .183 / .173. MayaZ
lower on four (VL-1).

## 5. The mapping and the statistics, read

**The Laya side.** One `predict(state, {"decision": q})` per item, as JevBench and Laya's users call it; `q` is
`{type, instructions = question}` plus `criteria` (dict key -> text for choice, list of level texts for score),
probabilities read back by key or by index and renormalised; an exception or a mistyped answer becomes an `error`
row with `choice: None` (tested with a `head_max_len=192` exception and a mistyped answer). Laya's own
temperatures are kept as shipped and then refitted on calib-dev on `log(probs)` exactly as MayaZ's are (the same
`fit_temperatures`, clamp [0.5, 5], `min_n` 50; a uniform row has flat logits and is temperature-invariant). The
head budget is Laya's: 192 tokens of options, no tournament in 0.3.3, which is what the 974 + 94 overflows are
(VL-3) and what the caveat says. The fp16 T4 run against the CPU fp32 JevBench run is a dtype difference the
write-up discloses; 231 / 231 agreement with the published per-task flags says the CPU path is the published one.
The text asymmetry on empty descriptions (VL-5) is the one place the two models did not read the same words.

**The MayaZ side.** Suite and diagnose items (options with `description`) go through `Model.decide`, the served
path with the release's temperatures, renderer and tournament above 64 options; training-format items (options
with rendered `text`) through `Model._probs` at the release's render config, all <= 64 options (`DIRECT_MAX`). One
ONNX thread per process, four processes. The parity of this path with the stored Gate 1, proxy and yes/no readings
(section 1) is what makes the write-up's "equal exactly" true.

**The statistics.** Per set: Wilson 95 % on each accuracy; MayaZ minus Laya with a 1,000-draw bootstrap over the
set's `group` ids (seed 0) and the exact two-sided McNemar on the discordant pairs; by type and option bucket;
pooled balanced accuracy on noul items; ECE (top label, 10 bins) / Brier / NLL as shipped and after the refit.
Gate 1 through the locked `summarize` and `paired_bootstrap` (500 draws, seed 0, group resamples). Proxy through
the locked `selection_score` / `proxy_score`. All directions and signs verified (section 1); the McNemar test
reproduces the binomial (tested); the CI test checks containment and width only, not coverage, which is fine for
a comparison and would not be for a gate.

**What the evaluation can and cannot say.** It is one seed (two) against one external model on 32.8k items,
unregistered, with a comparator that the write-up itself says is below its current package's capability on the
many-option sets. It can say what it does: Laya leads capability on the external sets and on MayaZ's own dev
sets, MayaZ leads on the structural suites it was built to pass and on footprint, and the V2 line is 16.5 pt from
the victory condition on JevBench. It cannot rank s4 against s5 (every seed difference sits inside its CI except
injection, where the lottery is the known cause), and it must not be used to (VL-4).

## 6. Before the write-up is cited

**Fix first (small, no training, no Kaggle):** the ECE sentence (VL-1); the neutral / MayaZ-trained split of the
first table and Reading 1's count (VL-2); "scored as wrong" with the 94 and the per-set `errors` (VL-3); the
roadmap note that calib-holdout is spent and the Phase 6 step 7 decision, recorded before the seed or soup choice
(VL-4); the efficiency table's 321.9 / 290.0 with the recipe max beside them, the item-set footnote and the
warm-up exclusion (VL-6); the refit keys and direction, the hand-entered blocks marked, a group CI on JevBench
(VL-7). **Then, cheap and worth it:** `option_desc` through `option_text` and a Laya re-run on wide_k / order / ood
(VL-5), so the three largest numbers in the write-up are on the same words. Nothing here touches a locked
evaluator; `research/IMMUTABLE.sha256` is 24 / 24 OK today.

**What the record now supports.** The measurement is sound and reproduces; the comparison is fair in orientation,
order and levels, conservative on the items Laya cannot take, and unequal in one text detail on the suites MayaZ
wins by the most. The write-up over-reads it in one sentence (calibration), under-labels it in two rows (PAWS,
prompt-injections) and spends a reading the roadmap reserved. With those corrected it is the honest external
reading the series has lacked since g10: a 17M model that is exactly order-invariant, abstains on off-topic input
and fits a 512 MB box, and that is 16.5 pt behind a 421M model on the benchmark the roadmap set as victory.

## 7. Counts

Critical 0, High 1 (VL-1), Medium 4 (VL-2, VL-3, VL-4, VL-5), Low 2 (VL-6, VL-7).
