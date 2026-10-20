# Fable audit: V2 17M after Gen C (post-generation gate)

Independent, read-only audit, 2026-10-20, of `4fbe401..HEAD` (21 commits, 37 files: g14 judging, the pre-Gen-C audit
fixes, the yes/no dev set and the B11 scan built on a Kaggle CPU kernel, the reported-only contrast, Gen C g15 and its
verdict) on `v2-research`, against `doc/V2_17M_ROADMAP.md` rev. 2 and the earlier audits (`FABLE_AUDIT_GEN_B.md`
B1-B12, `FABLE_AUDIT_PHASE_1.md` S1-S12, `FABLE_AUDIT_PHASE_0.md` Q1-Q18, P25). HEAD was 5fa3821 when the audit
started; 7e10c32 (the roadmap's g15 result note) landed during it and was read. "Verified" = read at the cited line or
produced by the cited command on this box (`.venv`, nice'd, no GPU, no Kaggle, no downloads, no model inference; the
51k training files were not streamed - the data report, the manifests and the Kaggle scan output stand in for them;
`runs/v2gen_g1{0,4,5}` per-run JSON and the small dev sets read locally). Aggregates only; no item text, per-item
prediction or address appears here. The sealed halves, the pressure set and calib-holdout were not opened.

Engineer decisions taken as given (2026-10-20): the 1,024-position select-then-read architecture is dropped and the
next generation renders at 512 positions; the g14 51.1k mix (`train_r6_kd`) is carried forward; the needle problem is
attacked through data, not memory expansion; g10-m1 stays the yardstick.

## 1. Verdict

**PASS WITH FIXES.** The g15 verdict is correct and reproduces from the raw run files: both recipe means fail against
g10-m1 and nothing was promoted. Needle error .634 -> .617 (sel_off: delta -1.8 pt, floor 2.4 pt, CI [-7.1, +2.8])
and .610 (sel_on: -2.4 pt, CI [-7.3, +2.8]); sel_off regresses PAWS +4.8 pt (CI [+3.6, +5.9], floor 3.9); sel_on
regresses injection +12.6 pt (CI [+6.4, +19.1], seeds .138 / .250 / .648 / .362) and calib-dev (.7610 vs threshold
.7620); peak VmHWM 637-693 MB (sel_off) and 385-554 MB (sel_on) against 400 MB; JevBench, anchor and proxy A pass on
both; `recipes_judged_against_incumbent` 9 (3 + 2 + 1 + 1 + 2); the training-file sha in the judged record equals the
data report's (3dd9f323, by-block counts sum to 51,089). The amendment (targets needle, yes/no contrast reported
only) was committed 2026-10-19 13:57:10, the kernel re-staged 15:19:44 after the first push died in pytest collection
(no candidate trained), the kernel ran 7,133 s and the inputs were downloaded 2026-10-20 10:36: the pre-registration
is credible. Hash lock 24/24 OK, locked evaluators and `IMMUTABLE.sha256` unchanged in scope, `ruff` clean on every
changed file, the 36 tests of the touched test files pass, no commit carries a trailer. B1, B2, B5, B6, B10, B11,
B12 and P25 are closed; B7 and B8 are closed in code.

Two High findings concern what is being concluded from g15, not the FAIL itself. The yes/no gain (+5.4 / +4.8 pt,
all of it HelpSteer2-format adequacy) is evidence for "mix + 1,024 positions" against "h3 + 512 positions" on an
in-distribution family whose baseline reading is a wrong prior (g10-m1 answers "no" to 57 % of helpful responses);
g14 - the recipe actually carried forward - has never been scored on the yes/no set, and the same models read only
+4 pt on the proxy's 200 HelpSteer2 items (g14: +1.7), so "the g14 mix works exactly as intended" is not established
by anything in the record (C1). And the RSS number that decides every generation is a history-dependent transient:
the same ~1,100-token request costs +0, +104, +239 or +366 MB depending on what came before, identical runs differ
by 170 MB, and the Phase 0.5 microbench that was relied on before dispatch under-predicts the server path by
100-300 MB at comparable lengths with the same ONNX Runtime; the 400 MB conclusion for 1,024 positions stands, but
the 512-position headroom (g14 at 297-336 MB on requests of at most 641 tokens) has never been measured for the
K = 20-64 requests the renderer allows (C2).

## 2. Findings

| ID | Area | Finding | Evidence | Sev. | Conf. | Proposed fix |
|---|---|---|---|---|---|---|
| C1 | Yes/no contrast as mix evidence | The contrast is sound as a measurement (item CI [+2.7, +8.0] / [+2.2, +7.3] over 1,335 items, MDE 3.7-3.8 pt, computed exactly as `contrast_diagnostics` says; recipe means .638 / .631 vs .584 reproduce from the score files) but not as evidence for the g14 mix. (a) The whole gain is the adequacy family (+12.7 / +12.8 pt; fact +0.4 / -0.8), whose items share the training block's template (`User request: ... Assistant response: ...`, `build_proxy_dev.py:176`); g10-m1 never saw it (`train_h3` has no HelpSteer2 block) and its yes-recall on adequacy is .43 against a gold yes-rate of .82, i.e. balanced accuracy at chance (.517) for a prior reason; g15 raises yes-recall to .67 and balanced accuracy to .644. (b) The gain is the same on short (<= 1,800 chars: .523 -> .617 / .652) and long items (.522 -> .662 / .631), so it is not a 1,024-position window effect - but it is still measured on arms that differ from g14 in the render. (c) g14 was never scored on the set; its only HelpSteer2-val reading is proxy adequacy +1.7 pt (200 items, 32 gold-no), and the g15 arms read +4.0 / +4.4 pt on those same 200 items, 8 pt less than on the 546 yes/no items - the proxy's no-class is too small to say more. (d) The roadmap now records the yes/no gain as validation of the mix (7e10c32). | `research/v2-17m/judged_g15.json` `contrast_*`; `runs/v2gen_g15/yesno/*.json`, `runs/cpujob_yesno/yesno_scores/*.json` (`by_family`, yes-recall, length split: scratch over the 1,335 items); `runs/v2gen_g1{0,4,5}/proxy/*.json` by family; `doc/V2_17M_ROADMAP.md` Gen C decision note | High | High | Score g14's four seeds on the yes/no set on a Kaggle CPU kernel (`kaggle_stage_cpujob.py --job yesno --models g14-kd-s0,...`; the models are in the g14 kernel output) and record the reading in `judged_g14.json` as a post-hoc diagnostic, never a criterion; read adequacy gains as in-distribution template learning (Q5/B1), fact as the out-of-template reading; amend the roadmap note to "consistent with, not validated". |
| C2 | RSS measurement validity | The judge's RSS is the server's VmHWM over the JevBench run (single uvicorn worker, one ORT thread, fp32, `pgrep` of the one server process: a fair single-process measure of the deployment path). But the per-request `runtime.hwm_mb` the server returns shows the peak is not a property of the request: at 512 positions the 606-token request (K 5, long_policy, public) adds +107-110 MB in every g10/g14 run; at 1,024 positions the three consecutive 1,064-1,153-token requests add +119 then +366 MB (sel_off s3), +116 then +332 (s0), +104 / +0 / +239 (sel_on s0), +110 / +0 / +67 (s1) - identical inputs, identical graphs, peaks 385-693 MB. VmRSS at the peak request is 636 MB, so the memory is really resident, consistent with O(L^2) attention intermediates (+110 MB x (1,118/606)^2 = 374) plus glibc fragmentation with the ORT arena off (`runtime.py:22`) under a varying request sequence. The Phase 0.5 microbench (R3 closed: 345 MB at (1,536, 64); 253-350 MB at 1,024 positions) runs one synthetic shape four times in a fresh process: +65 MB at 1,061 tokens where the server adds +107 at 606 and +160 at 1,536 where the server adds +366 at 1,118 - same `onnxruntime==1.23.2` locally and on Kaggle, so the gap is the allocation pattern, not the version. Consequences: the g15 conclusion holds (8 of 8 runs above g14's peak, 6 of 8 above 400 MB by 100-290 MB, the two at 385 / 386 inside the 170 MB run-to-run spread), but "too heavy for 17M" over-attributes to the activations what allocator policy might halve (untested: arena on with a shape cap, `malloc_trim`, jemalloc); and at 512 positions the headroom is unmeasured for the requests the renderer allows (`max_tokens` 1,536: K 20-64 at 1,213-1,536 tokens) since JevBench never exceeds 641 tokens; INT8 weights would not change any of this (activation-driven). | `runs/v2gen_g1{0,4,5}/jevbench/*/mayaz-17m-C/{results.jsonl,memory.json}` (`runtime.hwm_mb`, `usage.input_tokens` per request, aggregates); `scripts/jevbench_run.py:36-48,80,96-105`; `src/mayaz/runtime.py:17-25`; `doc/runs/microbench_0.5_m1.json`; `scripts/microbench_onnx.py:21-47`; `server/requirements.txt:4` | High | High | Before any Gen is trained: a Kaggle CPU job that drives the g14 release through the server (`scripts/bench_server.py` path, `MALLOC_ARENA_MAX` as deployed) with a mixed-length replay including K 20 / 64 at 512 positions and logs `hwm_mb` per request; re-open R3 with that number; decide the allocator policy (arena with a shape cap vs trim) before Phase 6 and make the judge's RSS read the same path. |
| C3 | Needle slice structure | The slice is 240 calib-dev choice items (median needle 25 tokens, K 2 for 77 items and up to 13 or more for the rest, mean chance .287) hidden at a uniform depth in 600 / 1,200 / 2,400 words of calib-dev filler. Rendered head-only at 512 positions the needle lies fully inside the window for 103 items (600: 56, 1,200: 29, 2,400: 18 of 80 each); at 1,024 for 160. g10-m1 reads .434 on the 103 and .314 on the 137 (prior level); g14 .483 / .319. So for a 512-position recipe the slice is 57 % unanswerable by construction, a perfect model reaches error about .39, and clearing floor + CI against .634 needs about +12 pt on the visible 103. Neither alternative render raises the count: the Phase 0.6 selector keeps 77 needles fully (BM25 on question + options cannot find a 25-token needle with little lexical overlap; `head_keep` 64), `tail_frac` .25 keeps 90 - which is why sel_on's needle is flat, and a sharper reason than "the selector makes no measurable difference". The 1,024-position arms also read .378 / .372 on the 160 needles inside their window against g14's .483 on the 103: more window, less reading. g14 itself already reads needle .611 (seeds .621 / .625 / .583 / .613), the same as the Gen C arms at 1,024. | `data/gate1/suites/needle.jsonl` (meta `filler_words`, `depth`; 240 items), `data/mayaz_v2_17m/calib_dev.jsonl`, `render_item` at 512 / 1,024 with `select` / `tail_frac` (tokeniser only, scratch); `runs/v2gen_g1{0,4,5}/gate1/*/preds_mayaz-17m_s0.jsonl` restricted to the needle ids (aggregates); `doc/runs/ratchet_g14-kd.json` `gate1_summary_bs` | Medium | High | Have the judge report, next to the locked needle criterion, accuracy on the window-visible and hidden subsets (deterministic from the recipe's render config and the suite; no new evaluator); pre-register for the next Gen that the gain must sit on the visible subset with the hidden subset flat (a rise there would mean prior learning or leakage); design the data block for the visible window (section 4). |
| C4 | Proxy split comparability | `baseline_proxy_split.unseen` .361 is scored on 832 items (extraction, adequacy, nli, HelpSteer2 ordinal, multi_hop_long) and the recipes' `unseen` .259 / .275 on 350 (extraction, multi_hop_long), so the record reads like a 10-pt regression on unseen sources. On the same 350 items g10-m1 reads .241, g14 .251, g15 .259 / .275. Extraction (SQuAD, K 4) is at .254-.261 for every model since g10, i.e. chance; multi_hop_long .215 (g10) -> .303 (sel_on) is the one family the selector moved. | `judged_g15.json` `proxy_split`, `baseline_proxy_split`; `scripts/v2_judge_generation.py:304-317`; per-family recipe means from `runs/v2gen_g1{0,4,5}/proxy/*.json` (scratch) | Medium | High | Score the baseline on the recipe's unseen set (sources unseen by both) and print both numbers; note extraction as a chance-level family in the proxy manifest. |
| C5 | RSS criterion reads the wrong runs | `judge_jev` takes `vmhwm_max_mb_run` as the max over the baseline's and the candidate's runs (`[*runs, *runs_b]`), and `resolve_rss` labels it "peak VmHWM of the recipe's JevBench runs". g14's recorded 335.8 MB is g10-m1-s0's peak; g14's own runs peak at 302.3 / 332.0 / 332.3 / 296.9 MB. Immaterial for g15 (candidate > baseline). | `scripts/ratchet.py:86` (locked); `scripts/v2_judge_generation.py:175-186`; `memory.json` of the eight runs | Low | High | In the judge (unlocked), recompute the max over the recipe's `jev_runs` only and keep the ratchet's value as `vmhwm_max_mb_any`. |
| C6 | Record precision | (a) "Inside the seed floor" is true for sel_off (-1.8 vs 2.4 pt) but not sel_on (-2.40 vs 2.38 pt): sel_on clears the floor by 0.01 pt and fails on the CI upper bound (+2.8 pt), the rule's second clause (`judge_gate1`: `delta < -floor and ci95[1] < 0`). (b) sel_on's calib-dev FAIL is .7610 vs .7620: 0.0009, about one item of 1,315, carried by the collapsed seed (.7468). (c) The reported-only contrast carries `"status": "PASS"` at a 1-pt floor in `contrast_report`; it decides nothing but reads like a verdict. | `scripts/ratchet.py:52-54`; `doc/runs/ratchet_g15-sel_on.json` `G1_target`, `calib_dev`; `judged_g15.json` `contrast_report`; commit 5fa3821, roadmap g15 note | Low | High | Judge: name the deciding clause in `reason` ("needle CI upper +2.8 > 0"); roadmap wording for sel_on; label the reported-only entry `"status": "REPORTED"`. |
| C7 | Stability check and the collapsed seed | `G1_stability` allows `ceil(rate_a x S_b)` collapses (error > .40); with g10-m1-s0 at .45 the yardstick itself is 1-in-4 collapsed, so every candidate may collapse one seed in four on injection without failing stability for as long as g10-m1 is the baseline. sel_on s2 (.648; recall .46 / .36 / .24 / .40, the seen wording included) is counted and allowed; s3 (.362; recall .76 / .73 / .67 / .57) is under the threshold and invisible to the check. Not blind, permissive by inheritance; `G1_others` caught it through the mean (+12.6 pt). | `scripts/ratchet.py:94-113`; `doc/runs/ratchet_g15-sel_on.json` `G1_stability`, `injection_recall_by_wording`; `ratchet_g10-m1`-era seed errors .45 / .10 / .18 / .17 | Low | High | Pre-register in the next amendment an absolute promotion rule (no seed above .40 on injection, and recipe-mean seen-wording recall >= the baseline's non-collapsed seeds) so the yardstick's weakness is not inherited; print per-seed seen-wording recall in the judge's reason. |
| C8 | Preflight failure class | The slim Kaggle package ships `tests/` wholesale but `scripts/` selectively (`SCRIPTS` tuple), so a test that imports an unshipped script breaks collection in the kernel's preflight: second occurrence (`test_fit_dualteacher`, now `test_soup_v2`), one wasted GPU session and about 1.4 h. The fix (module-level skip) is right. | `scripts/kaggle_stage_v2gate.py:25-27,40`; commit 1cf28fe; `data/kaggle/v2gen_g15/` mtime 15:19:44 vs amendment 13:57:10 | Low | High | Stager runs `pytest --collect-only -q -p no:cacheprovider tests/model tests/train` inside `data/kaggle/v2_code/code` before `kernels push`; or skip by a shared helper that checks the script's presence. |
| C9 | Gate 1 preds diagnostics | `state_tokens` / `state_kept` in the Gate 1 predictions are rendered with the default config (`render_item(..., tok)`), not the release's `render.json`: the g15 files say 480-497 tokens kept on every needle item while the model's `tokens` reach 1,361. Diagnostic fields only; scores unaffected. | `scripts/v2diag_evaluate.py:106-112`; `runs/v2gen_g15/gate1/*/preds_*.jsonl` (aggregates) | Low | High | Render the diagnostic with `_MODEL.render`. |
| C10 | Dev-set integrity (Q12 extended) | `data/yesno_dev/yesno_dev_{A,B}.jsonl` are untracked and not hash-locked; the judge, the stager and the CPU job read them unverified. Today both sha256 equal the manifest's (2f766d46, 8edbf1bf). | `git ls-files data/yesno_dev` empty; `sha256sum` vs `yesno_dev_manifest.json` | Low | High | A test that checks both dev sets against their manifests (as proposed for the proxy), or add them to `IMMUTABLE.sha256`. |
| C11 | Gen C latency gate | The roadmap's Gen C gate includes "latency at JevBench lengths is within budget"; nothing measured it (`latency` PENDING since g10, bench cleared by P25). The JevBench wall time doubled (48-60 s vs 24-37 s for 231 items on the same box) but the per-request `server_ms` medians are confounded by the two trainers' CPU load. Moot for Gen C; latency has not been measured since g5 for any recipe. | `doc/V2_17M_ROADMAP.md` Gen C gate; `memory.json` `run_wall_s`; `results.jsonl` `runtime.server_ms`; `best.json` `bench: null` | Low | High | Fold into C2's server replay (p50 / p95 per bucket at 0.1 vCPU on a Kaggle CPU kernel, nice'd) so the next promotion has a latency reading. |

Verified as claimed (no finding): `sha256sum -c research/IMMUTABLE.sha256` 24/24 OK; `git diff 4fbe401..HEAD` on
`IMMUTABLE.sha256`, `ratchet.py`, `mayaz/eval`, `mayaz/proxy.py` empty (`proxy_eval.py` gained `--prefix`, it is not
locked); `ruff check` clean on the 11 changed scripts, kernels and tests; `pytest` on `tests/eval/test_judge.py`,
`tests/train/test_soup_v2.py`, `tests/data/test_build_yesno_dev.py`, `tests/data/test_scan_train_overlap.py`,
`tests/train/test_v2_candidates.py` 36 passed (27 s); 0 `Co-Authored-By` / `Claude-Session` trailers in 21 commits;
g15 ratchet criteria reproduce (needle / PAWS / injection seed errors and means, floors from the pooled MAD, CI
rules, RSS = max of the eight `memory.json`, calib-dev and proxy A thresholds, anchor rule -3 pt); g14's verdict
(every no-regression PASS, `noul_vs_baseline` +1.1 pt vs floor 2.2, item CI [-4.2, +6.4], MDE 7.5) reproduces;
`attempts_against` 9; `apply_amendment` sets `targets` / `judge` / `contrast` and the kernel record is untouched; the
reported-only path (`decides: false` -> `contrast_report`, test `test_amendment_passes_a_reported_only_contrast_through`);
the training file's sha travels from the data report into `generation.json` (`train_sha256`) and the judged record
(B12); r6 report: `train_h3` + r2's WANLI 2,000 and HelpSteer2 1,800 + the two-wording injection block 2,180, base
36,952, 6,397 targets changed, by-block sum 51,089; every g15 run: 4,788 steps, 306,534 samples, `templates_with_prior`
0, `band_weight` 0, parity argmax 1.0, `render.json` with `max_positions` 1,024 (and `select` true for sel_on only);
the yes/no set: 1,335 items (fact 789 BoolQ val, adequacy 546 HelpSteer2 val), licences cc-by-sa-3.0 / cc-by-4.0 with
pinned revisions, 0 exact overlap with any of the 12 protected sets after the build, 4 adequacy items dropped as
MinHash near-duplicates of `train_r6_kd`, halves by group hash, pools exhausted so `take` = all eligible; the B11
scan (Kaggle CPU, 619 s): 0 exact state overlap of `train_r6_kd` with any protected set, 2 JevBench near-duplicates
(base block), 0 near-duplicates with the yes/no set, 557 HelpSteer2-block items share a >= 20-char line with a yes/no
item - checked on the readable pair (232 proxy HelpSteer2 items vs 546 yes/no adequacy items): 192 items share a
line, 172 of them only the `<extra_id_1>Assistant` turn marker (one key), the other 35 through 119 keys of 1-6 items
each (template boilerplate), so the commit's reading holds; Gate 1 near-duplicates concentrate in the V1 base
(1,444 of 1,677) and the injection block (70, plus 108 segment hits: the templated jailbreak lines of B11); the
balanced-accuracy scorer is the same `proxy_score` for both metrics and the judge's `noul_score` equals the kernel's
`score_all` for all 12 runs; `best.json` seeds carry `yesno` paths that exist, `bench` null with the P25 note; the
selector / head cut difference is the only difference between the arms (`recipe_key`); `pick_recipe` and the Q1
refusal unchanged; the CPU job ran build, scan and the three scoring workers in 812 s with `OMP_NUM_THREADS` 1.

## 3. Status of prior items

| Item | Status | Where |
|---|---|---|
| B1 item CI, family split, MDE | Closed (every judged record since g13; reported, never deciding) | `v2_judge_generation.py:335-356`, `judged_g1{3,4,5}.json` |
| B2 contrast over the incumbent, attempt count, decision in writing | Closed (g13 / g14 amendments; `recipes_judged_against_incumbent`) | `generations/g1{3,4}.amend.json`, `v2_judge_generation.py:359-366` |
| B3 gold arm definition | Closed as a rule (roadmap note); no gold arm since | `V2_17M_ROADMAP.md` g12 note |
| B4 injection signature | Closed as reporting (`recall_by_wording` per run in the judged record); thresholds never pre-registered (C7) | `judged_g1{3,4,5}.json` |
| B5 / Q11 roadmap fidelity | Closed (dated notes for 0.4, Gen A, B, B', B'', g14, Gen C and the g15 result) | e0e7410, 7e10c32 |
| B6 JevBench in selection rationales | Closed (standing rule; superseded messages named) | roadmap "Standing rules" |
| B7 / Q14 soup barrier | Closed in code (`chord_barrier`, item SE); the g10 reading recomputed as 0.71 pt at alpha .5 without an SE (no per-item correctness kept): "not refuted" | `soup_v2.py:46-59`, `barrier_g10_m1.json` |
| B8 ratchet verdict | Closed in code (`res["verdict"] = verdict`); `ratchet_g10-m1.json` still says `FAIL` with an empty reason for the promoted recipe | `v2_judge_generation.py:477`; `doc/runs/ratchet_g10-m1.json` |
| B9 amendment timing in the record | **Open** (credible by file times for g10 and g15; the judge still records no download time and checks nothing) | `grep download v2_judge_generation.py` empty |
| B10 MuSiQue family | Closed as a rule (`FAMILY_TRAIN_BLOCK`; no mix in g15 trains on it, so the family stayed in selection); the Q4 distractor rebuild is still not done | `v2_judge_generation.py:258-301` |
| B11 / Q8 near-duplicate scan | Closed (Kaggle CPU scan, per-set and per-block counts; the HelpSteer2 segment reading verified above on the readable pair) | `doc/runs/scan_train_r6_kd.json` |
| B12 / S9d shas in the record | Closed | `kaggle_stage_v2gen.py:74-77`, `judged_g15.json` `train` |
| P25 bench pointer | Closed (`bench: null`, dated note) | `best.json` |
| Q5 in-training proxy families | Closed as reporting, with a comparability defect (C4); load-bearing again in C1 | `judged_g15.json` `proxy_split` |
| Q12 proxy files unlocked | Open, now also the yes/no files (C10) | - |
| Q6 / Q7 latency | Open (C11) | - |
| Q16 `valid_weight` needs `onnx` | Open | `v2_judge_generation.py:68` |
| R3 memory at L = 1,536 | **Re-opened** (C2): the microbench does not predict the server path | `microbench_0.5_m1.json` |
| S3, S4, S5-S8, S9a/b, S10, S11 | Unchanged (out of scope) | - |

## 4. Before Gen D

The roadmap's "Gen D" is the lr 2e-4 generation; the next generation the engineer describes is a data-side needle
generation at 512 positions. Give it its own dated entry so the two are not confused.

**Fix first (small code, one CPU kernel; nothing trains before these):**

1. **C1**: score g14's four seeds on the yes/no set (Kaggle CPU `yesno` job with `--models g14-kd-s0,...,s3`; the
   releases are in the g14 kernel output) and write the reading into `judged_g14.json` as a diagnostic. Until then the
   carried-forward mix has no yes/no reading at 512 positions; the record should say "consistent with, not validated".
2. **C2 / C11**: one Kaggle CPU job drives the g14 release through the server with a mixed-length replay (JevBench
   lengths plus K 20 and K 64 requests at 512 positions, `MALLOC_ARENA_MAX` as deployed) and logs `hwm_mb` and
   `server_ms` per request. This is the number the 400 MB criterion and Phase 6 actually depend on; today it is
   unmeasured above 641 tokens. Decide the allocator policy from it.
3. **C3 / C4 / C5 / C6**: judge reports needle accuracy on the window-visible and hidden subsets; the baseline's
   unseen score on the recipe's unseen set; RSS from the recipe's own runs; the deciding clause in `reason`.
4. **C7 / B9**: the next amendment carries the absolute injection rule and is checked against the download time.

**The data-side needle block - a falsifiable design at 512 positions, head-only render:**

- *Why head-only*: of the three renders available within 512 positions, head-only keeps the most needles fully in the
  window (103 of 240; selector 77, tail .25 90). More positions is out. So the attack can only act on the visible
  103, where g10-m1 reads .434 and g14 .483 against .83 for calib-dev choice items without filler
  (`calib_dev_by_type` in every g15 training record): the trainable skill is reading a short item through 300-400
  tokens of unrelated text, not retrieval.
- *What*: "needle-in-filler" views of existing base-block items (string states of at most about 60 tokens, the Gate 1
  needle shape; choice and noul types), each embedded once at a depth drawn so the whole needle lies inside the
  512-position state budget of that item (compute it with `render_item`, do not assume a word count), in filler
  concatenated from training-pool states of long sources already in the mix (dbpedia14 / cfpb rows of the r6 base and
  other base sources; never calib-dev, which is exactly the Gate 1 filler). Target = the original's target (the KD
  noise views set the precedent: the teacher never saw the filler, so no new teacher pass); `group` = the original's.
  2,000-3,000 views. Cap: either base pays as in r5 or a dated engineer override as in g14 - decide before the build,
  not after a crash.
- *Licence*: no new source, so none; `check_trainable` runs in the builder and at load (P10).
- *Contamination*: exact + segment keys (`exclusion_keys.txt` covers calib-dev / holdout / test; Gate 1 needle filler
  is calib-dev, so it is covered) + MinHash of every view against every protected set, on a Kaggle CPU kernel with
  `scan_train_overlap.py`; required: 0 exact and 0 near-duplicates against the Gate 1 needle suite and the yes/no set,
  segment hits reported by block; JevBench, the pressure set, the sealed halves, calib-holdout, the proxy and the
  yes/no set are never inputs (the filler pool is the training file only).
- *Arms and controls*: arm 1 = `train_r6_kd` + the block, 4 seeds, head_seed 0, plain M1, 512 positions; the control
  is g14 itself (same mix, same render, 4 seeds, needle .611, visible-subset .483), which separates "the block" from
  "the mix"; the judged comparison stays g10-m1 (the rule), the attribution reads against g14. No gold / perm arm is
  needed: the block adds no new labels. An optional arm 2 (views at uniform depth, so most needles are cut) tests
  whether the gain is reading or merely more passes over base items; pre-register it or leave it out.
- *Pre-registered criterion (amendment before dispatch)*: promotion = every no-regression criterion (PAWS, injection
  with the C7 absolute rule, noise, wide_k, calib-dev, proxy A, JevBench, anchor, RSS from the C2 path) AND the locked
  needle target vs g10-m1 (delta < -floor, CI upper < 0). Reported, not deciding: the gain must sit on the visible
  103 (prediction: >= .55 from .48) with the hidden 137 unchanged at about .32 (a rise there means prior learning or
  leakage and voids the reading); yes/no dev with its item CI; attempt count (this would be the 10th recipe against
  g10-m1).
- *Stop rule*: if the visible-subset accuracy does not move beyond its own seed floor, the slice is a reading-capacity
  limit of the 17M encoder at 512 positions and further needle data is futile; the roadmap's Gen D (lr) or the
  segment-embedding line is next, not a third needle mix.
- *To verify on a Kaggle CPU job, not here*: the block's overlap scan; the g14 yes/no reading (C1); the server replay
  (C2). Nothing above touches a locked evaluator; `research/IMMUTABLE.sha256` stays as it is (24/24 OK today).

## 5. Counts

Critical 0, High 2 (C1, C2), Medium 2 (C3, C4), Low 7 (C5-C11).
