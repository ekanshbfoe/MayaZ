# Fable audit: V2 17M after Gen A, Gen B and Gen B' (post-generation gate)

Independent, read-only audit, 2026-10-19, of `781096a..HEAD` (17 commits, 28 files: Gen A close-out and soup barrier,
Gen B g11, Gen B' g12, the Gen B'' g13 build) on `v2-research`, against `doc/V2_17M_ROADMAP.md` rev. 2,
`doc/audits/FABLE_AUDIT_PHASE_1.md` (S1-S12) and `doc/audits/FABLE_AUDIT_PHASE_0.md` (Q1-Q18, P25). "Verified" = read
at the cited line or produced by the cited command on this box (`.venv`, CPU, nice'd, no GPU, no Kaggle, no
downloads; `runs/v2gen_g1{0,1,2}` and `data/mayaz_v2_17m/train_r{4,5}_*` streamed locally). g13 is training on Kaggle
and is not judged here; only its build and its judging plan are. Aggregates only; no item text, per-item prediction
or address appears here. The sealed halves, the pressure set and calib-holdout were not opened.

Engineer decisions taken as given: Gen A judged no-regression only with `prefer: stab` (amendment of 2026-10-18); the
soup barrier read at alpha 0.5; Gen B' built on `train_h3` rather than `train_r2`; Gen B'' kd-only with the injection
block swapped (2026-10-19).

## 1. Verdict

**PASS WITH FIXES.** The mechanics are sound: the hash lock holds (24/24 OK), the locked evaluators have an empty diff
in scope, `pytest -q` 447 passed (13 deselected: slow/gpu markers), `ruff` clean, no commit carries a trailer; the
r4/r5 builds reproduce their reports byte-for-byte (sha256 of every file and input), ids are unique, every V1 base
row keeps both option-count views (0 partial rows), no yes/no or BoolQ item was dropped, every non-base block is
byte-identical to `train_h3` except the swapped injection block, which is byte-identical to `train_r2`'s 2,180 rows
(w0 1,091 + w1 384 + w2 357 + w3 348, a strict superset of h3's 1,091 w0 items by id and state); the 5,911 KD targets
equal `train_r3_kd`'s for the same ids, the 99 KD noise views copy their original, the 387 BoolQ items without a
teacher (343 base + 44 views) carry smoothed gold .9 and no teacher probability exists for them; 0 exact-state
collisions with proxy A/B, Gate 1, V2 calib-dev and V1 eval; `train_r5_kd` shares 48,911 ids with `train_r4_kd`
with identical targets. The kernel records show no confound between g12 kd and g10-m1 beyond the train file: 4,686
steps, 300,000 samples, template priors 0, `band_weight` 0 (the `band_gate: "gold"` key is inert), parity argmax 1.0,
and the loader draws a seeded permutation per epoch (`train/data.py:105`), so item order in the file does not matter.
P24, S1, S2 (as a tool) and S9c are closed.

Two High findings must be fixed **before g13 is judged**. The evidence that teacher labels help is weaker than the
record says: all three "pre-registered contrast passed" readings are 1-SE seed-floor tests on a 350-item set whose
item-level 95 % CIs all include zero (g12 kd - gold +2.0 pt, CI [-1.9, +5.7]; g11 kd - gold +1.7 [-2.2, +5.6];
kd - perm +2.4 [-0.6, +5.9]), and against the incumbent g10-m1 (noul .542, never computed by the judge) the kd arms
read +2.5 / +3.7 pt with CIs [-1.4, +6.7] / [-2.6, +9.4]; the gain is entirely the in-distribution adequacy family
(HelpSteer2 validation, +5.7 pt) while fact (BoolQ validation) is -1.7 pt (B1). And g13 carries no improvement
criterion at all: it is judged no-regression only against g10-m1, so a PASS promotes a mix whose only claimed
benefit has never been tested against the incumbent, after eight arms have already been tried against the same
baseline and the same suites (B2). Both fixes are small (one judge feature, one dated amendment file).

## 2. Findings

| ID | Area | Finding | Evidence | Sev. | Conf. | Proposed fix |
|---|---|---|---|---|---|---|
| B1 | Gen B / B' contrast statistics | The contrast "kd beats gold by more than the seed floor" is a one-SE test: `seed_floor_criterion` sets floor = max(1 pt, robust seed SD x sqrt(1/4 + 1/4)), i.e. about one standard error of the difference of means, so under the null it passes about one time in six. The g12 floor was 1.08 pt only because the gold arm's four seeds happen to be tight (noul SD 0.24 pt) while the incumbent's seeds spread 3.0 pt (s0 .574, s1 .501, s2 .545, s3 .547). The generalisation unit is the item: the noul score is item-weighted balanced accuracy over adequacy (200 items, **32 gold-no**) and fact (150 items, 53 gold-no), and an item bootstrap (300 draws, recipe means) gives g12 kd - gold +2.03 pt, 95 % CI [-1.91, +5.67]; g11 kd - gold +1.69 [-2.23, +5.56]; g11 kd - perm +2.43 [-0.58, +5.90]; g12 kd - g10-m1 +2.51 [-1.43, +6.66]; g11 kd - g10-m1 +3.70 [-2.57, +9.37]; g12 kd - g11 kd -1.19 [-5.67, +2.53]. Per family vs the incumbent: g12 kd adequacy .573 vs .516 (+5.7 pt, the HelpSteer2-validation family, in-distribution per Q5) and fact .559 vs .576 (-1.7 pt, BoolQ validation); g11 kd adequacy +7.0, fact -0.6. The judge records neither an item CI nor the minimum detectable effect S2 asked for; the commit messages read the three passes as established ("Gen B showed the teacher labels help"). | `scripts/v2_judge_generation.py:212-245,250-256`; `src/mayaz/proxy.py:30-48`; `runs/v2gen_g1{0,1,2}/proxy/*.json` + `data/proxy_dev/proxy_dev_{A,B}.jsonl` (scratch script, aggregates); `doc/runs/ratchet_g1{1,2}-kd.json` `noul_vs_*` | High | High | Report the contrast with an item-bootstrap 95 % CI next to the seed floor and state the MDE (about 4 pt at 350 items) in the criterion; split it by family (fact vs adequacy) so an in-distribution HelpSteer2 gain is not read as "noul improves"; read the three passes as "consistent direction, not established" in the record. Any promotion of a kd mix must show the contrast **vs the incumbent** (B2), not vs a gold arm. |
| B2 | Gen B'' judging plan | g13's four candidates have `targets: []`, `judge: true` and no `contrast` (verified in the staged `run_v2gen.py`: 0 occurrences). The judge's contrast can only name recipes inside the generation (`contrast_criteria` reads `scores[ref]` from the generation's own runs), so nothing in the roadmap's Gen B gate ("noul balanced accuracy improves") is enforced for g13; `pick_recipe` promotes the sole recipe on a no-regression PASS, which replaces the baseline, moves the JevBench anchor and resets `failed_in_a_row`. Forking paths: g13 is the ninth arm judged against g10-m1 on the same eight Gate 1 slices, calib-dev, proxy A and JevBench after g11 (3 arms) and g12 (2 arms) failed; each arm faces about 14 criteria whose fail rule is "CI lower bound > 0" or a 1-SE floor, so a true-null arm fails roughly 40 % of the time (1 - .975^8 x .84 x .84) while an arm with a true regression under one floor passes almost always, and nothing records how many arms a hypothesis has consumed. Dropping the gold arm also removes the only within-generation reference, so a g13 result cannot be attributed to the injection swap versus seed luck except through g12 kd (a different file, four seeds, injection seed errors .27-.41). | `research/v2-17m/generations/g13.json`; `data/kaggle/v2gen_g13/run_v2gen.py`; `scripts/v2_judge_generation.py:240-245,259-267,357-358`; `doc/V2_17M_ROADMAP.md:146` | High | High | Before the g13 download: (a) extend `contrast.over` to accept `"baseline"` (noul from `best.json` seeds' `proxy` files, which exist for g10-m1) and pre-register it for g13 in a dated `g13.amend.json` committed before the results are downloaded; (b) record in `judged_g13.json` the attempt count against g10-m1 (arms and generations) and the item CI of B1; (c) decide now, in writing, that a g13 PASS without the baseline contrast is "no regression, not promoted" or that promotion is allowed only with the contrast; (d) treat g13 as the last mix variant before Gen C unless it passes both. |
| B3 | Gold arm as a control | The gold arm is not a gold control relative to the incumbent. `train_h3`'s base BoolQ items (2,454 + 143 views) carry V1-teacher soft targets (`label_source` teacher / teacher_gold_mix: base 22,768 + 7,353 of 36,952 in r4 are V1-KD); `train_r4_gold` replaces them with smoothed gold .9 (less information than the baseline had) while `train_r4_kd` replaces them with dual-teacher KD (gold mass min .539, mean .857). So "kd > gold" partly measures "soft BoolQ targets vs hard", and the gold arm's own regressions (CondaQA +9.0, injection +18.2, PAWS +1.5, calib-dev .760) partly measure the loss of V1 KD on BoolQ. The family split agrees: g12 kd - gold is +2.9 pt on fact (BoolQ) and +1.3 pt on adequacy; g11 +1.8 / +1.7. g12 has no permuted arm, so the S1 confound (smoothing strength, not teacher knowledge) is back for the one contrast g12 reports. | `data/mayaz_v2_17m/report_train_r4_{gold,kd}.json` (`changed_by_block`, `relabel_profile`); label-source profile of r4 by block (scratch); `scripts/build_genb_mix.py` gold mode | Medium | High | If a gold arm returns, define it as "incumbent targets everywhere + WANLI/HelpSteer2 smoothed gold" (base BoolQ keeps its V1-KD target), so the single difference is the new blocks' labels; otherwise read kd-vs-gold as "soft vs hard BoolQ" and rely on the perm comparison (g11, +2.4 pt, CI [-0.6, +5.9]) for "teacher knowledge". |
| B4 | Injection diagnosis | The Gate 1 injection error is 1 - recall at 95 % benign pass (a strict operating point), not an argmax error: per-item argmax error of g12 kd is .17 vs the baseline's .17 and balanced accuracy .79-.86 vs .76-.94, so the +12.5 pt regression is a score-separation regression. Its signature supports the wording reading: seen-wording (w0) recall .83-.96 (baseline's non-collapsed seeds .89-.98) but held-out wordings w1-w3 .41-.77 (baseline .69-.93) and wording flip rate .24-.32 (baseline .11-.28). The baseline's own figure (.223) is carried by one collapsed seed (.45; others .10/.18/.17; stab .37/.50/.09/.13), so the slice is bimodal and its MAD floor (.059 here, .032-.091 across gens) moves with each arm. The mechanism is under-determined: the two-wording r2 block protected gold in g11 (held-out recall .62-.93, error .152) but not clearly kd (one collapsed seed .498, others .18-.20, held-out recall .35-.90), and the g13 swap changes three things at once (wording diversity, block size 1,091 -> 2,180, base -1,089 choice/score items). Gate 1's four wordings are disjoint from the four training wordings except w0 (`v2mix.py:22-28`, `build_gate1.py:41-43`), so the test is a genuine transfer test. | `src/mayaz/eval/gate1.py:134-141`; `doc/runs/ratchet_g1{0,2}-*.json` `gate1_summary_bs` (per-seed `recall_by_wording`, `wording_flip_rate`, `balanced_accuracy`); per-wording argmax errors from `runs/v2gen_g1{0,1,2}/gate1/*/preds_*.jsonl` (aggregates) | Medium | High | Pre-register g13's expected signature before its results are read: held-out-wording recall at or above the baseline's non-collapsed seeds, flip rate <= .25, no more collapsed seeds than G1_stability allows; have the judge print `recall_by_wording` and the collapse count for the injection slice; record the swap's three simultaneous changes in the generation note. |
| B5 | Roadmap fidelity | `doc/V2_17M_ROADMAP.md` is unchanged in scope: Gen A's outcome (stab FAIL on noise/wide_k, M1 promoted, barrier PASS by decision), the Gen B revision to three arms, the Gen B gate as implemented (kd vs gold / perm at the seed floor; no "proxy-dev above its floor" test beyond no-regression), Gen B' and Gen B'' exist only in commit messages, a builder docstring and JSON. The Gen B entry still shows two arms on `train_r2`; Gate 0.4 still reads "Spearman rho >= 0.6" (Q11). | `git diff 781096a..HEAD --stat -- doc/` (ratchet/barrier JSON only); roadmap lines 54, 141-146 | Medium | High | Add dated decision notes under Gen A and Gen B (A result; B three arms and verdicts; B' mix and verdicts; B'' design and its judging rule from B2) before Gen C is drafted. |
| B6 | JevBench in selection | The judge never selects on JevBench (test `test_promotion_tie_break_never_uses_jevbench`), but the human selection of the kd arm for g13 cites it: 7122d02 lists "the best JevBench (.445)" among kd's merits, 01ed721 lists "JevBench (.449 vs .437)" among its passes. The differences (+0.8, +1.2 pt on 231 items) are inside the +-6.5 pt CI; the roadmap says JevBench "is never used for selection or tie-breaks". The gold arms' G2_anchor FAILs (-0.9, -1.4 pt, CI lower bound < -3 pt) are legitimate no-regression uses. | commit messages 7122d02, 01ed721; `doc/V2_17M_ROADMAP.md:15`; `doc/runs/ratchet_g1{1,2}-*.json` `G2_anchor` | Medium | High | Strike JevBench from arm-selection rationales in the record (a note in `judged_g12.json` or the roadmap that the kd choice rests on the contrast and Gate 1 only); keep reporting it as the anchor. |
| B7 | Gen A soup barrier | The engineer's reading is the better statistic, the script's is not: `soup_v2.py` defines barrier = mean(endpoints) - min(interior), which with endpoints .680 (s0) and .643 (s1), a 3.7 pt gap, reports 1.29 pt that is mostly the chord's slope; the deviation from the chord is 0.22 / 0.71 / 0.37 pt at alpha .25 / .5 / .75, so the curve is within noise of linear. But the SE of a difference between two readings on the 700 items of proxy A is about 1.2-1.8 pt, so the gate "< 1 pt" has no power either way (Q14 open); the endpoint readings match the kernel's proxy A for s0 / s1 exactly (.680 / .643), and the s0-s1 gap itself is 2-3 SE, i.e. the two seeds differ substantively on proxy A. The barrier JSON records the decision but no SE. | `scripts/soup_v2.py:10-11,72-75`; `doc/runs/barrier_g10_m1.json`; `runs/v2gen_g10/proxy/g10-m1-s{0,1}.json` | Low | High | Define barrier as max over interior points of chord(alpha) - curve(alpha); evaluate on A + B (1,500 items) or on the calib-dev loss; write the SE into the JSON; read the Gen A gate as "not refuted". |
| B8 | Ratchet file verdicts | The judge rewrites `doc/runs/ratchet_<recipe>.json` after patching `criteria` and `reason` but never `verdict`, which stays ratchet.py's value computed with `--target ""` (G1_target FAIL, missing `[""]`): `ratchet_g10-m1.json` says `"verdict": "FAIL"` for the promoted recipe with an empty reason; g11/g12 files say FAIL for the right reasons by coincidence. | `scripts/v2_judge_generation.py:328-337`; `doc/runs/ratchet_g10-m1.json` top level | Low | High | Set `res["verdict"] = verdict` (and `targets: []`) before the final `write_text`; regenerate the g10 file. |
| B9 | Gen A amendment timing | `recorded_before_results: true` is self-declared, but the timestamps make it credible: the amendment file and its commit are 11:49:49 local (2d2bdfd); the g10 kernel was staged at 11:08:52, ran 4,541 s with Gate 1 and the in-kernel ratchets in its last 3 minutes, and its outputs were downloaded at 12:27-12:43; at 11:49 at most the first runs' calib-dev could have been visible in the Kaggle log. The amendment moved the reading from "paws/condaqa must improve" (which the roadmap never asked of Gen A) to no-regression and pre-registered `prefer: stab`, which then failed on its own merits (noise +1.9, wide_k +1.9 pt, CIs above 0). | `research/v2-17m/generations/g10.amend.json` mtime; `data/kaggle/v2gen_g10/` mtime; `runs/v2gen_g10/timeline.json` (ratchets at 4,367-4,540 s); `git log --format=%ci` | Low | High | Have the judge record the gate run's download time next to the amendment and refuse an amendment whose commit postdates it; nothing to redo for g10. |
| B10 | Proxy selection score and MuSiQue | The g11 arms' proxy A (.731-.737 vs .654, +8 pt, floor 1.3 pt) comes entirely from `multi_hop_long` (.62-.71 vs .20-.28) because `train_r2`/`r3` contain the MuSiQue block built by the same generator as the proxy family (Q4 title shortcut, Q5 in-distribution); JevBench did not move (.429-.445 vs .437) and g12 (no MuSiQue) sits at .652-.653. `pick_recipe` promotes on proxy A, so among passing recipes any mix with MuSiQue wins automatically. Q4/Q5 are now demonstrated, not hypothetical, and Gen C adds the long-state block. | `runs/v2gen_g11/proxy/*.json` `by_family` (aggregates); `doc/runs/ratchet_g11-*.json` `proxy_dev`; `src/mayaz/proxy.py:19` | Low | High | Before Gen C: rebuild MuSiQue distractors (Q4) for both block and family, or exclude `multi_hop_long` from `SELECTION_FAMILIES` while the block is in training; report proxy A split into in-training and unseen families (Q5). |
| B11 | Segment-level overlap (pre-existing) | Exact-state overlap is 0 everywhere, but at the 20-char segment level (the Phase 1b `segment_keys`) 116 of the 2,180 r5 injection items and 63 base items share a line with a Gate 1 suite item (and V1 eval: templated jailbreak prompts), and 434 of 2,000 OOD items share one with a held-out set I did not open (V1 calib-holdout/test or V2 holdout/test) or a fold item. These blocks are unchanged since `train_h3`, so nothing in scope introduced it, but Q8's MinHash scan against the training files has still not been run and the OOD number is large. The paired ratchet is unaffected (same suite on both sides); absolute suite errors are mildly optimistic. | scratch script over `train_r5_kd` vs `data/interim/dualteacher/exclusion_keys.txt`, attributed with the readable sets (proxy, Gate 1, V2 calib-dev, V1 eval, V1 calib-dev) | Low | Medium | Run the MinHash/segment scan of `train_h3`/`r5` against every protected set and record per-suite near-duplicate counts in the data report; for the OOD block, identify which held-out set the 434 partners are in (the engineer may open calib-dev; holdout must stay sealed). |
| B12 | Provenance in the judged record | S9d still open: the kernel record (`gen/generation.json`) and `judged_g1{1,2}.json` carry no training-file sha; the generation specs name files only. The shipped `report_train_r{3,4,5}_*.json` (S9c, closed) carry the sha, so provenance is recoverable from the Kaggle dataset, not from the judged output. `teacher_probs.jsonl` and the `train_r*` files remain unlocked except through manifests (Q12 pattern). | `runs/v2gen_g12/gen/generation.json` keys; `research/v2-17m/generations/g1{2,3}.json`; `scripts/kaggle_stage_v2train.py:27-37` | Low | High | Write `train_sha256` (from the report) into each candidate at staging and copy it into `judged_<gen>.json`. |

Verified as claimed (no finding): `sha256sum -c research/IMMUTABLE.sha256` 24/24 OK; `git diff 781096a..HEAD` on
`ratchet.py`, `gate1.py`, `proxy_eval.py`, `mayaz/proxy.py`, `mayaz/eval` empty; `pytest -q` 447 passed (2 min);
`ruff check .` clean; 0 `Co-Authored-By` / `Claude-Session` trailers in 17 commits; P24 closed (`TrainConfig.__post_init__`
rejects unknown `band_gate` / `schedule` values, test); S1 closed (`train_r3_perm` via `permute_probs`, same task x gold
profile, `band_gate: "gold"` in every Gen B arm, inert at `band_weight` 0); S2 closed as a tool (contrast criterion and
`judge: true` no-regression path committed 11:04 on 10-18, g11 downloaded 21:36); S9c closed (`report_train_r3_*`,
`r4_*`, `r5_kd` exist and the stager ships them; `data/kaggle/v2_17m_data` holds `train_r5_kd.jsonl` + its report);
r4/r5: every sha256 in the reports and manifests reproduces (`h3` 1f35a758, `r2` dc01aa50, probs 2984226f,
`r4_gold` 131b5452, `r4_kd` 0503ad40, `r5_kd` 5b132de6); 50,000 items, 0 duplicate ids, block counts as reported
(r4 base 36,952, r5 base 35,863, PAWS 3,177, applies 1,000, OOD 2,000, noise 1,980, WANLI 2,000, HelpSteer2 1,800,
injection 1,091 / 2,180); 3,800 / 4,889 dropped base items are whole rows of choice/score items (0 rows with a view
missing, 0 noul or BoolQ dropped), sources as reported; non-base, non-relabel items have the same core fields and
targets as `train_h3`; added WANLI/HelpSteer2 items share no group with h3 (builder assertion) and no exact state
with any protected set; r4 gold and kd differ on exactly 6,010 targets; every target sums to 1 with gold on top; KD
gold mass min .5389, mean .8571; the 44 gold-only BoolQ views = 16 whose original is in the mix without a teacher +
28 orphans, all .9; barrier endpoints equal the kernel's proxy A for s0 / s1; training records identical across
g10-g12 M1 runs except the train file (steps 4,686, samples 300,000, lr 1e-4 / head 3e-4, 6 epochs, EMA off, LLRD 1,
`balance_yes` off, `band_weight` 0); proxy noul composition adequacy A 97/15, B 71/17, fact A 50/28, B 47/25 (yes/no);
`pick_recipe` honours `prefer` only among passing recipes and refuses without a proxy score (Q1); `no_target_g1`
asserts the locked ratchet's `missing == [""]` before replacing the criterion; the g11 draft's band gate and the
final spec agree; the stager's recipe-collision check (P2) and the `>= 2 baseline seeds` check are in place.

## 3. Status of prior items

| Item | Status | Where |
|---|---|---|
| S1 permuted control, band gate | Closed (g11); the smoothing confound returns in g12 without a perm arm (B3) | 9507b76, `build_genb_mix.py:39-53` |
| S2 Gen B gate as code | Closed as a tool; statistics weak (B1), no MDE recorded, no baseline contrast (B2) | 31a8468, `v2_judge_generation.py:212-245` |
| S3 post hoc label on Phase 1b gates | **Open**: no "post hoc" marker in `phase1b_teachers.json` or the manifest | `grep` empty |
| S4 "cancels the lean" wording | **Open** | `src/mayaz/teachers/prompts.py:5` |
| S5 PAWS fold by segment | Open (moot unless the cross-fit is rebuilt) | `build_dualteacher_folds.py` |
| S6 `fit_bias_temp` floor | Partial: overflow fixed with `logaddexp`, no slope floor | `calibrate.py:26,60` |
| S7 parity assert | Open (recorded, not asserted) | `deberta_crossfit.py:214,238` |
| S8 licence call in pool build | Open | `grep check_teacher_trainable` (tests only) |
| S9a/b | Open / n.a. | - |
| S9c r3 build reports shipped | Closed (r3, r4, r5 reports; stager copies them) | `kaggle_stage_v2train.py:33-37` |
| S9d shas in the generation spec | **Open** (B12) | `generations/g1{1,2,3}.json` |
| S10 / S11 / S12 | Open (Low) / Open (Low) / none needed | - |
| Q5 in-training proxy families | **Open and now load-bearing**: the noul gain vs the incumbent is adequacy only (B1); proxy A +8 pt from MuSiQue (B10) | - |
| Q6 / Q7 latency, gate label | Open (no new microbench) | - |
| Q8 MinHash against train / Gate 1 / eval | Open; segment-level numbers in B11 | `build_proxy_dev.py:243-256` |
| Q9 / P9 soup-vs-soup | Open (no soup mode; `best.json` note defers to Phase 6) | `v2_judge_generation.py:371` |
| Q10 / R17 v2train pin | Not re-verified; the fused v2gen path used by g10-g13 records the pinned revision | `runs/v2gen_g10/timeline.json` job |
| Q11 roadmap fidelity | **Open, worse** (B5) | roadmap unchanged in scope |
| Q12 proxy files unlocked | Open | `IMMUTABLE.sha256` |
| Q13 JSON-state selection | Open | - |
| Q14 barrier power | Open; re-measured head-aligned, SE still not in the JSON (B7) | `barrier_g10_m1.json` |
| Q16 `valid_weight` needs `onnx` | Open | `v2_judge_generation.py:68` |
| P24 `band_gate` validation | Closed | b715909, `loop.py:48-51`, test |
| P25 bench copied on promotion | **Open**: `best.json.bench` for g10-m1 is still `runs/bench_g5/g5-h3-e6.json` | `best.json` |

## 4. Before g13 is judged

1. **B2**: add `contrast.over: ["baseline"]` to the judge (noul from `best.json` seeds' proxy files) and pre-register it
   for g13 in a dated amendment committed before the download; record the attempt count; decide in writing whether
   a no-regression PASS without the baseline contrast promotes.
2. **B1**: print the item-bootstrap CI and the per-family split next to every `noul_vs_*` criterion; state the MDE.
3. **B4**: pre-register the injection signature (held-out-wording recall, flip rate, collapse count) and print
   `recall_by_wording` in the judge.
4. **B8**: fix the stale `verdict` in the ratchet files (one line) so `judged_g13.json` and its ratchet file agree.

## 5. Before Gen C

- **B3**: redefine any future gold arm as "incumbent targets + new blocks smoothed gold", or read kd-vs-gold as
  "soft vs hard BoolQ"; keep the perm comparison as the teacher-knowledge test.
- **B10 / Q4 / Q5**: rebuild MuSiQue distractors or exclude `multi_hop_long` from the selection score while the block
  is in training; report in-training vs unseen proxy families. Gen C selects on exactly this family.
- **B5 / Q11**: bring the roadmap up to date with dated decision notes for Gen A, B, B', B''.
- **B6**: strike JevBench from arm-selection rationales.
- **B7 / Q14**: fix the barrier statistic and report its SE; **B11 / Q8**: run the near-duplicate scan against
  train; **B12 / S9d**: shas into the judged record; **P25**: re-bench the promoted recipe or clear `bench`.
- Keep `research/IMMUTABLE.sha256` untouched (24/24 OK today); none of the above touches a locked evaluator except
  through the judge, which is unlocked.

## 6. Counts

Critical 0, High 2 (B1, B2), Medium 4 (B3, B4, B5, B6), Low 6 (B7-B12).
