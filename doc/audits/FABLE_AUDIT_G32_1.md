# Fable audit: V2 32M after Generation 1 (g32-1 lr screen + g32-1c confirm; post-generation gate)

Independent, read-only audit, 2026-10-30, of `c82458e..HEAD` (5 commits, 23 files: the 32M Phase 1.0 holdout seal
and the tier-aware pipeline, the g32-1 lr screen and its verdict, the proxy-dev-32 builder and build, the g32-1c
confirm run and the 32M `best.json`) on `v2-research`, against `doc/V2_32M_ROADMAP.md` rev. 4 (§4.1 step 2 defines
this audit: verdict reproduction, logic, edge cases, memory traps, deviations from the roadmap) and the earlier audits
(`FABLE_AUDIT_GEN_C.md` C1-C11, B-, S-, Q-series). HEAD was b620050 throughout. "Verified" = read at the cited line or
produced by the cited command on this box (`.venv`, `nice -n 15`, no GPU, no Kaggle, no downloads, no model
inference; the 57,388-line training file was streamed once for an id / exact-state intersection, nothing else large
was read). Aggregates only; no item text, per-item prediction or address appears here. The sealed halves, the
pressure set, calib-holdout and holdout-32's items were not opened (holdout-32 was hashed and id-intersected only).

Engineer decisions taken as given (2026-10-30): the mandate (no pivot, 4-seed recipe means, $0, 100k soft cap,
licence warnings non-blocking for private training, measurement-integrity rules binding); the g32-1 amendment
(screen rule, partition, confirm with seeds 2-3 re-using the screen seeds); the reserved eval-only sources of
proxy-dev-32.

## 1. Verdict

**PASS WITH FIXES.** Every number in `judged_g32-1.json` and `judged_g32-1c.json` reproduces from the raw run files
(8 runs x 15 fields, 0 mismatches): Gate 1 errors via the locked `mayaz.eval.gate1.summarize` over the nine suites,
calib-dev from `train_summary.json` (or, for the three g32-1 runs whose summary was not downloaded, from the
timeline's full-precision `trained` events: the 4-decimal values typed from the log are exact), JevBench accuracy
from `summary.json`, peak VmHWM as the max of `memory.json` samples, proxy half A / half B and yes/no accuracy from
the score files. Recipe means reproduce (lr 5e-5 .7928, 8e-5 .7890, 1.2e-4 .8061; 4-seed lr 1.2e-4 .8005, seed SD
.0071, SE .0035; JevBench .4794; injection .146 with seeds .047 / .022 / .218 / .297; PAWS .131; CondaQA .531;
needle .492; wide_k .101; ood .106; noise .109; applies .094; order 0; peak RSS 328.5-338.9 MB). The decision
followed the pre-registered rule exactly: top-two gap .8061 - .7928 = .0133 > one seed SE .011, so the higher mean
decides (the lower-lr tiebreak was not reached); exclusion (d) did not fire (no arm with 2 of 2 seeds over .40 on
injection; PAWS hedge share .09-.17 against F12's .48-.57); partition (a) (mean >= .765) applied and was followed.
The pre-registration is credible: the amendment was committed 2026-10-30 13:29:44 IST, the g32-1 kernel started
about 13:33:40 IST (JevBench ledger timestamps minus the timeline offsets), the g32-1c candidate file was committed
16:47:29 and its kernel started about 16:57:41. `best.json` is internally consistent (4 seeds, paths exist, 4-seed
means equal the record) and is readable by the stager, the ratchet and the judge under `MAYAZ_RESEARCH=research/v2-32m
MAYAZ_TIER=mayaz-32m`. The shipped ONNX is the chunked graph (132 Softmax nodes over 10 layers against 8 in the dense
17M graph). Hash lock unchanged (`tests/test_immutable.py` 2 passed, 2 skipped), `ruff` clean on the 13 changed
Python files, 8 builder tests, 43 judge tests and 7 candidate-runner tests pass, no commit carries a trailer. holdout-32
is the V1 test split byte for byte (sha 354d47cb on all three copies) with 0 id and 0 exact-state hits in
`train_r9_nodrop`; proxy-dev-32 has 0 id / exact-state hits against the training file, calib-dev, Gate 1, the 17M
proxy, the yes/no set and holdout-32.

Two High findings concern what Generation 2 would be judged with, not Generation 1 itself. The selection set the
roadmap names for 32M (proxy-dev-32 half A) exists but is wired nowhere: the records and `best.json` carry the 17M
proxy, the judge's by-recipe path hard-codes `data/proxy_dev`, the post-hoc proxy-dev-32 scoring the amendment
promised is staged and not run, and the set's reliability gate is unmeasured (G1). And the roadmap's §1.1 training mix
still lists four of proxy-dev-32's reserved sources (HWU64, SNIPS, API-Bank, UltraFeedback) plus DocNLI's SQuAD
origin, with the reservation recorded only in a commit message and a docstring and enforced by no code (G2).

## 2. Findings

| ID | Area | Finding | Evidence | Sev. | Conf. | Proposed fix |
|---|---|---|---|---|---|---|
| G1 | Selection set for Gen 2 | Roadmap §5: "Selection: calib-dev; proxy-dev-32 half A (D1); yes/no dev". What exists: (a) every proxy number in both judged records and in `best.json` `seeds[].proxy` is the 17M proxy (`runs/v2gen_g32-1*/proxy/*.json`, n 1,500, families `multi_hop_long` etc.; intent reads .96-.97 because MASSIVE / CLINC are in the r9 base: Fable Q5 / B10 in-distribution). (b) The judge's by-recipe path loads `data/proxy_dev/proxy_dev_{A,B}.jsonl` unconditionally (`v2_judge_generation.py:742-743`) and `selection_a` scores against those items; `CONTRAST_METRICS` likewise (`:309`). With `MAYAZ_RESEARCH=research/v2-32m` a Gen 2 judge run would therefore select on the 17M proxy. (c) The amendment pre-registered "the screen releases are scored on [proxy-dev-32] post hoc on Kaggle CPU and reported"; the sweep is staged (`data/kaggle/proxy32_sweep_s{0,1}`, 18:06 IST, 59 models including the 8 32M runs) but no score file exists locally and neither record nor `best.json` carries a proxy-dev-32 reading. (d) The §1.1 / §1.3 gate "recipe-level split-half reliability >= 0.8" for proxy-dev-32 is unmeasured; the commit's ".609" is the stored 17M r2 reading on the old set. | `judged_g32-1c.json` `recipe_4seed.proxy_A`; `best.json` seeds; `runs/v2gen_g32-1/proxy/g32-1-lr12e5-s0.json` `by_family`; `scripts/v2_judge_generation.py:309,479,738-750`; `data/kaggle/proxy32_shards.json`; `ls runs doc/runs | grep proxy32` empty of scores; `doc/V2_32M_ROADMAP.md` §1.1, §5 | High | High | Before Gen 2 is designed: dispatch the staged proxy32 sweep (Kaggle CPU, no GPU), run `proxy_gate.py --proxy data/mayaz_v2_32m --prefix proxy_dev_32 --candidates 'research/v2-32m/generations/g32-*.json'` and record the reliability; add `proxy32` (A / B, per seed and recipe mean) to `judged_g32-1c.json` and `best.json` `seeds[].proxy32`; give the judge a proxy set parameter (`--proxy-dir/--proxy-prefix` or `MAYAZ_PROXY=data/mayaz_v2_32m:proxy_dev_32`) that also selects the best.json seed key, with a test that the 32M research dir refuses the 17M proxy; keep the 17M proxy as "reported, not selected on" per §1.1. |
| G2 | Reserved sources vs the §1.1 mix | proxy-dev-32 draws from HWU64 test, SNIPS test, API-Bank level-1 test, SQuAD validation, StrategyQA, UltraFeedback, Yelp test, RTE validation, SciTail test and 2Wiki validation, described as "a source reserved for evaluation, which the 32M mix may not use" (`build_proxy_dev_32.py:5-7`; commit bfb9062 "engineer-approved reserved sources"). The roadmap's §1.1 mix table still names HWU64 and SNIPS (intent block), API-Bank (tool selection), UltraFeedback ratings (adequacy block) and DocNLI "(SQuAD origin)" (policy block) as training sources, and the Appendix A.2 provenance table lists them as training licences. No roadmap amendment records the reservation; nothing in code enforces it: `check_trainable` is a licence gate, `FAMILY_TRAIN_BLOCK` keys on block names, and no `RESERVED_SOURCES` constant exists (`grep -rn reserved scripts src` finds only the schema's reserved tokens). The builder's own docstring says the 32M mix "must scan against this set (`scan_train_overlap.py --extra`) before training" - a procedure, not a check. Same-source different-split items would make the proxy in-distribution exactly as B10 found for MuSiQue; HWU64 is already the text ancestor of SLURP / MASSIVE in the base (22 exact + 6 near drops at build). | `scripts/build_proxy_dev_32.py:5-20,56-59`; `doc/V2_32M_ROADMAP.md:157,160-163,570-575`; `src/mayaz/data/v2mix.py` (no reserved list); `research/v2-32m/proxy_dev_32.json` `families.*.by_source`, `licences` | High | High | A dated roadmap amendment to §1.1 that strikes HWU64, SNIPS, API-Bank and UltraFeedback from the mix (intent keeps Banking77 / CLINC150 / MASSIVE / MTOP; tools keep BFCL / ToolBench; adequacy keeps HelpSteer2) and either drops DocNLI or excludes its SQuAD-origin rows; a `RESERVED_SOURCES` tuple in `mayaz.data` (the ten proxy-dev-32 sources, plus the holdout / yes-no / Gate 1 sources already protected) that the 32M mix builder and `run_v2_candidates.load_items` refuse with a test; `scan_train_overlap.py --extra data/mayaz_v2_32m/proxy_dev_32_{A,B}.jsonl` on the Kaggle CPU scan of every 32M mix, counts in its data report. Record in the manifest that Yelp (non-commercial), RTE (research use) and SNIPS (unverified) are evaluation-only under the mandate and never enter `releasable` arithmetic. |
| G3 | How the generation was judged | Both judged records were assembled by hand from the raw files, not written by `scripts/v2_judge_generation.py`: the g32-1 download has no `gen/generation.json` (the judge reads it unconditionally, `:916`), and the records carry none of the judge's fields (per-recipe `verdict` / `criteria`, `floor_report`, item CI, `proxy_split`, `times.amendment_before_results`). For a baseline-setting generation with no promotion this is tolerable, but it means (a) the pre-registration timing check the judge now records (B9, `record_times`, `:690-712`) was not exercised - verified here by hand instead; (b) the roadmap's promotion rule (§1: "beats the incumbent by >= 2 x SE on the selection score, SE = pooled seed SD / sqrt 4") is not what the judge implements: `calib_dev_recipe` / `proxy_recipe` are no-regression seed floors (`max(.01, 1.4826 MAD sqrt(1/S_a + 1/S_b))`), a gain is required only through a pre-registered `contrast` (`improvement_criterion`, floor-based) or `targets` (locked ratchet), and `pick_recipe` promotes the max of the passing recipes by proxy then calib-dev (`:253-266,296-303,724-733`). At 32M the two rules differ: 2 x SE on calib-dev is .007; the floor rule gives max(.01, .0051) = .01. | `runs/v2gen_g32-1/gen/` (no `generation.json`); `judged_g32-1*.json` keys; `scripts/v2_judge_generation.py:253-303,690-733,916`; `tests/eval/test_judge.py` 43 passed | Medium | High | State in both records that they were hand-assembled and reproduced by this audit; for Gen 2 run the judge (`MAYAZ_RESEARCH=research/v2-32m MAYAZ_TIER=mayaz-32m ... --by-recipe --amend`), after G1's proxy parameter lands; reconcile the promotion rule in writing before the Gen 2 amendment: either implement the roadmap's 2 x SE clause in the judge (pooled SD over both recipes' seeds, with a test) or amend §1 to the floor rule the code applies; the amendment names the rule it is judged by. |
| G4 | Winner's curse and the 32M noise floor | The screen pair of the chosen lr read .8091 / .8030 (mean .8061), the confirm pair .7966 / .7932 (.7949): a 1.1 pt gap against a 2-seed-mean SE of .005 at the measured SD .0071 (t about 1.6, consistent with picking the best of three arms on two seeds). The within-arm screen SDs (.0005 / .0027 / .0043) understated the seed noise by 2-10x, so the amendment's SE .011 (17M SD .015) was a sound conservative choice, but the seeds themselves say the arms were separated by about 1.3 pt on a scale where 2-seed means wander by 1 pt. Consequences: (a) the 4-seed baseline .8005 is selection-biased upward (about 0.2-0.4 pt if the three lrs are near-equal in truth; the unbiased reading of the recipe is the confirm pair .7949 +- .005); (b) no `research/v2-32m/noise_floor.json` exists, so the single-candidate judge path falls back to `_calib_dev` .01 (`:941-942`) and the stager silently copies the 17M floor into the kernel (`kaggle_stage_v2gen.py:66,45`); (c) 2-seed arms cannot resolve anything under about 1.5 pt of calib-dev at 32M. The roadmap's §4.2 wording ("then the winner x 4 seeds") would have produced an unbiased 4-seed baseline; the amendment's re-use of the screen seeds was recorded and approved, so this is a known cost, not a deviation. | `judged_g32-1c.json` `decision.screen_vs_confirm`; `runs/v2gen_g32-1*/timeline.json` `trained` events; scratch: SD / SE over the 8 calib-dev readings; `scripts/v2_judge_generation.py:941-947`; `scripts/kaggle_stage_v2gen.py:45,66`; `doc/V2_32M_ROADMAP.md` §4.2 | Medium | High | Write `research/v2-32m/noise_floor.json` from the four baseline seeds with the 17M procedure (`gate1.seed_floor` over the 4 preds + `_calib_dev` SD .0071; baseline-only floors computed here: applies .0094, condaqa .0318, injection .149, needle .0085, noise .0009, ood .0106, paws .0119, wide_k .010, order 0) and point the stager / judge at it; the Gen 2 amendment states: 4 seeds per decided arm, no 2-seed screens for decisions, the calib-dev baseline .8005 (biased) with .7949 (unbiased) beside it, and the promotion threshold in pt (2 x SE = .7 pt under §1, or the .01 floor under the code, per G3). |
| G5 | Injection seed instability and the floors it sets | Injection error by seed .047 / .022 / .218 / .297; per-wording recall on wording 2 is .94 / .98 / .67 / .36 (seeds 2-3 show the 17M F11 pattern short of the .40 collapse line). Two consequences for Gen 2: (a) the baseline-only floor is .149 (MAD over four seeds spanning .02-.30), so a candidate recipe at mean injection error about .29 passes `G1_others` no-regression; (b) `G1_stability` allows `ceil(rate_a x S_b)` collapses and the baseline's rate is 0, so one candidate seed over .40 fails stability - the absolute line and the floor disagree by a factor of two in what they tolerate. Also: lr 5e-5 seed 1 read .390, .01 under the collapse line (wording-2 recall .43); "0 of 6 collapsed; max .390" is correct at the threshold and the record should say how close exclusion (d) came. C7's proposal (an absolute promotion rule) was not carried into the g32-1 amendment. | `summarize` over `runs/v2gen_g32-1*/gate1/g32-1-lr12e5-s*/preds_mayaz-32m_s0.jsonl` (`injection.recall_by_wording`, `wording_flip_rate`); `scripts/ratchet.py:94-116`; `gate1.seed_floor` over the 4 baseline preds; `judged_g32-1.json` `decision.predictions.injection_collapses_at_most_1_of_6` | Medium | High | Pre-register in the Gen 2 amendment, as C7 asked: no seed over .40 (as code), recipe-mean injection error not above the baseline's .146 + 2 pt absolute (not the .149 floor), and per-seed minimum wording recall >= .50 reported in the judged record (`recall_by_wording` is already in `summarize`); add "segment embeddings + auxiliary injection head" (§4.3) to the failure analysis as the candidate this evidence motivates. |
| G6 | Memory: which path the 32M number measures | "rss_le_360 held (323-339 MB)" is the JevBench path: 231 requests, longest 641 tokens (57 over 512, 4 at 600 or more), VmHWM rising on 1-2 requests per run. The roadmap's gate is VmHWM <= 400 MB at 1,536 tokens on the replay path (§0.7), still "to measure" (§0.4; the 17M replay peaked at 397-531 MB, C2). The trained 32M chunked graph at <= 641 tokens already peaks at 323-339 MB, above the Phase 0 bench's 319.5 MB at 1,536 tokens (untrained head, synthetic shapes, fresh process) - the bench under-predicts the server path by the allocation-pattern effect C2 measured at 17M. The cpujob replay job cannot take a 32M release: `kaggle_stage_cpujob.py` never sets `job["tier"]` (the `JOB.get('tier')` branch in `run_cpujob.py:72` is dead) and its model patterns hard-code `mayaz-17m` (`:73,77,102`). Latency: JevBench-path `server_ms` p50 43-65 ms, p95 346-432 ms on the Kaggle CPU, not at 0.1 vCPU (D3: reported only; C11 still open). | `runs/v2gen_g32-1*/jevbench/*/mayaz-32m-C/{memory.json,results.jsonl}` (`runtime.hwm_mb`, `usage.input_tokens` aggregates); `doc/V2_32M_ROADMAP.md:135,598-610`; `scripts/kaggle_stage_cpujob.py:73,77,102,163-164`; `kaggle/cpujob/run_cpujob.py:72`; ONNX node counts (`onnx.load`, no inference): 3,518 nodes, 132 Softmax vs 1,158 / 8 for the dense 17M g10 release | Medium | High | Before Gen 2 dispatch: make cpujob tier-aware (`--tier`, patterns from the tier) and run the replay (`replay_server.py`, K 20 / 64 at 1,536, `MALLOC_ARENA_MAX` as deployed) on the g32-1-lr12e5 release on a Kaggle CPU kernel; record `rss_replay_peak_mb` in `best.json` beside the JevBench-path peak, and judge the 400 MB criterion on that number from Gen 2 on; the INT8 / embed8 agreement gate (§0.3) runs on the same release. |
| G7 | Hard-coded 17M residue | Places that still assume the 17M layout and would mis-handle a 32M generation without an error: `run_v2gen.py:67` locates the data folder by `v2_17m_report.json` (a 32M data dataset without that file fails `one()`); `kaggle_stage_v2gen.py:65-66` default `--best` / `--floor` to `research/v2-17m` (a Gen 2 staged without `--best research/v2-32m/best.json` ratchets against g10-m1 silently; the stager prints "against g10-m1" but does not refuse), `:89` reads the data report only from `data/mayaz_v2_17m/` (a 32M mix report elsewhere gives `train_sha256: null` silently; B12 regresses), `:120` the data dataset is `mayaz-v2-17m-data`; `v2_judge_generation.py:334` same report dir; `kaggle_stage_cpujob.py:163-164` stages the 17M best / floor unconditionally; `proxy_gate.py:182` reads only `mayaz-17m-C` for generation.json runs (fine: those are 17M). `ITEM_CAPS[TIER]` raises `KeyError` on an unknown tier string (loud, acceptable). `best.json` has `"tier": "mayaz-32m"` but no consumer checks it. | `kaggle/v2gen/run_v2gen.py:67-68`; `scripts/kaggle_stage_v2gen.py:65-66,89,120`; `scripts/v2_judge_generation.py:334`; `scripts/kaggle_stage_cpujob.py:163-164`; `scripts/run_v2_candidates.py:65-66` | Low | High | Derive the research dir, the best / floor defaults and the data-report dir from `--tier` in the stager and the judge; assert `best.get("tier", "mayaz-17m") == tier` in `stage_best` and the judge; make a missing data report fatal when `--tier` is not 17m; a test per rule. |
| G8 | Record precision | (a) Recipe means in `judged_g32-1.json` were averaged from the 4-decimal run values (applies .1227 vs .1226, condaqa .616 vs .6161, ood .0832 vs .0831 from full precision; injection .1459 vs .1458 in g32-1c): immaterial, but means should come from full-precision inputs. (b) "yes/no .659" is raw accuracy; the 17M records, the champion (.626) and the contrast metric `yesno_dev_bal_acc` use `score_all` (balanced accuracy): 4-seed .6487 (.6516 / .6491 / .6508 / .6431). (c) Exclusion (d) "PAWS hedging" was resolved without a number; F12 defines hedging as a P(yes)-in-.2-.8 share of .48-.57; the readings are .087-.172. (d) The §7 target-arithmetic row ("tracked every generation") is absent: 4-seed per-file JevBench easy .891 (vs 17M .729), original .448 (.417), hard .322 (.261); E+O 75.0 of 120, hard 35.8, total 110.8 of 231 against the 135 the target needs. (e) `best.json` lacks the `releasable` flag the mandate says every record carries (r9 is licence-gated by `check_trainable`, so `true`). (f) `wall_s` 8501 vs the timeline's 8498.7. | `judged_g32-1.json` `recipes`; `runs/*/yesno/*.json` `score_all`; `research/v2-17m/FAILURE_MODES.md:57-70`; `research/v2-17m/champion.json`; `results.jsonl` by `task_id` prefix (aggregates); `doc/V2_32M_ROADMAP.md` §7 | Low | High | Amend `judged_g32-1c.json` with the §7 row, the balanced-accuracy yes/no reading labelled as such, the F12 numbers for (d), and `releasable: true`; the judge (G3) produces all of these when it runs. |
| G9 | Roadmap and loop bookkeeping | No Generation 1 entry in the roadmap's execution log (`grep g32 doc/V2_32M_ROADMAP.md` empty; B5 / Q11 roadmap fidelity); `research/v2-32m/FAILURE_MODES.md` does not exist (§4.1 step 3; the 17M one is not to be assumed, rules v2 §2); no ledger row for the 8 runs (`results.tsv` has no g32 rows; `mayaz-experiment-tracker`); the length probe for the new incumbent at 512 / 1,024 / 1,536 (§4.1 step 1, sets `L_quality` and gates D4) has not run. The confirm run re-used the screen seeds against §4.2's letter ("then the winner x 4 seeds"), recorded in the amendment and approved (G4 carries the cost). | `doc/V2_32M_ROADMAP.md:399-430,583-617`; `ls research/v2-32m` | Low | High | Dated execution-log entries for g32-1 and g32-1c (results, decision, predictions held / missed, the flag on the grid's top); create `FAILURE_MODES.md` with the first 32M entries (injection seed instability at lr 1.2e-4, the chance-level CondaQA / needle slices); ledger rows; the length probe on a Kaggle CPU kernel before the Gen 2 design. |
| G10 | Local artefact integrity | The g32-1 download has no `gen/generation.json` and no `train_summary.json` for lr5e5-s1, lr8e5-s0, lr8e5-s1 (the fast-download rule fetches judge inputs first; calib-dev for those runs was typed from the log and equals the timeline's full-precision value at 4 decimals); the g32-1c s2 release `mayaz_fp32.onnx` is 0 bytes (partial download; s3 has no release folder at all). `best.json` references only preds / jev / proxy / yesno files, which all exist, so nothing judged is affected, but a local soup, replay, INT8 gate or re-export on s2 / s3 would fail or silently read a truncated file. `data/mayaz_v2_32m/proxy_dev_32_{A,B}.jsonl` and `holdout_32.jsonl` are untracked and not hash-locked (as the yes/no set, C10 open); today their sha256 equal the manifests (8dea178f / 6ddc8abf / 354d47cb). | `ls runs/v2gen_g32-1/gen/cands/*`, `runs/v2gen_g32-1c/gen/cands/*/mayaz-32m`; `sha256sum` of the three files vs `proxy_dev_32.json`, `holdout_32.json`; `git ls-files data/mayaz_v2_32m` empty | Low | High | Complete the two output downloads (or write a `PARTIAL` marker in the folders) before any local use of the s2 / s3 artefacts; a test that checks the 32M dev files against their manifests (the C10 proposal, extended), or add them to a non-evaluator hash list. |

Verified as claimed (no finding): `tests/test_immutable.py` 2 passed, 2 skipped; `git diff c82458e^..HEAD` touches
none of `research/IMMUTABLE.sha256`, `scripts/ratchet.py`, `src/mayaz/eval`, `data/gate1`; `ruff check` clean on the
13 changed Python files; `tests/data/test_build_proxy_dev_32.py` 8 passed, `tests/eval/test_judge.py` 43 passed,
`tests/train/test_v2_candidates.py` 7 passed (the two files crash at interpreter exit when run in one pytest process on
this box, a torch-teardown artefact, not a test failure); 0 `Co-Authored-By` / `Claude-Session` trailers in the 5
commits; every judged number reproduces (8 runs: calib-dev, 9 Gate 1 errors, JevBench accuracy, peak VmHWM, proxy A /
B, yes/no); the amendment's budget (2.5-3.5 h) held at 2.36 h (8,499 s, 6 runs, 2 workers) and 1.13 h for the confirm;
every run: 5,376 steps, 344,328 samples, `templates_with_prior` 0, parity argmax 200 / 200 with max |dlogit| <= 6.7e-6,
render 512 positions head-only (`select` false, `tail_frac` 0), `train_sha256` 4c34387c equal to the data report and
to the file on disk; backbone revision 1b8ba064 in the job, the timeline env and the amendment; JevBench dataset hash
dc3995d8 and checkout 7625ecb1 identical across the 8 runs and equal to the stager constant; the JevBench label
"Self-run on JevBench public items, unofficial" on every `memory.json`, in both records and in `best.json`; JevBench
never selected (the rule compared calib-dev means only; the anchor is `anchor_jev_acc` .4794 for the Gate 2
no-regression rule); the screen arms carry `arm.screen: true` and the confirm arms `false`; the in-kernel ratchet did
not run (`targets` empty, by design: nothing is promoted against 17M); `MAYAZ_TIER` / `MAYAZ_EXPORT_CHUNK` travel from
the stager through the kernel env into `run_v2_candidates` and the evaluators (`--tiers mayaz-32m`, `preds_mayaz-32m_s0`,
`mayaz-32m-C`); `tpu_router.PROTECTED_GLOBS` now covers both internal test copies, holdout-32 and proxy-dev-32; the
17M references in the record (g20 recipe .7607, champion s4 injection .080 / JevBench .407) match `judged_g20.json`
and `champion.json`; the proxy-dev-32 build: 1,500 items (1,000 choice, 350 noul, 150 score), halves 738 / 762 by
group hash, every item carries `group`, drops counted per family (intent 22 exact + 6 near, extraction 31 exact + 15
duplicate states, routing 1 duplicate), exact-key index over 36 local files + JevBench public (74,240 keys), MinHash
index over calib, holdout-32, Gate 1, the training file and JevBench public (76,902 texts), comparison questions
excluded from multi-hop, pinned revisions and licences per source; the builder's `select` is deterministic and its
drop accounting is tested; the lr 1.2e-4 PAWS seeds read .116-.140 with hedge share .09-.17 (no F12 at this lr on 32M).

## 3. Status of prior items

| Item | Status | Where |
|---|---|---|
| C1 g14 yes/no reading | Out of scope (17M closed; the champion's yes/no .626 is recorded) | `champion.json` |
| C2 RSS on the replay path | **Open**, now the 32M Phase 0.4 gate (G6) | §0.4, §0.7 |
| C3 needle visible / hidden subsets | Not reported for 32M (needle .492 on a slice 57 % unanswerable at 512 positions) | - |
| C4 proxy split comparability | Moot until G1 (no proxy-dev-32 reading yet) | - |
| C5 RSS reads the baseline's runs | Moot for Gen 1 (record lists the four seeds' own peaks); the judge fix is still pending | `v2_judge_generation.py` `resolve_rss` |
| C6 deciding clause in `reason` | Not exercised (judge not run, G3) | - |
| C7 absolute injection rule | **Open** (G5): not in the g32-1 amendment | `g32-1.amend.json` |
| C8 preflight collection | Closed (both kernels passed preflight; `preflight.log`) | `runs/v2gen_g32-1c/preflight.log` |
| C9 Gate 1 render diagnostics | Unchanged | `v2diag_evaluate.py` |
| C10 dev files unlocked | Open, extended to proxy-dev-32 and holdout-32 (G10) | - |
| C11 latency | Open (G6: JevBench-path p50 / p95 on a Kaggle core only; D3 says reported, never capped) | - |
| B9 amendment timing in the record | Closed in code (`record_times`), not exercised here (G3); verified by hand: 13:29:44 vs about 13:33:40 IST | `v2_judge_generation.py:690-712` |
| B10 / Q5 in-distribution selection families | Re-opened at the source level (G2) | - |
| B12 / S9d train sha in the record | Closed for Gen 1 (4c34387c in every candidate); regresses silently for a non-17M data dir (G7) | `kaggle_stage_v2gen.py:89` |
| Q12 proxy files unlocked | Open (G10) | - |
| Q16 `valid_weight` needs `onnx` | Open | `v2_judge_generation.py:68` |
| R3 memory at L = 1,536 | Open (G6: the Phase 0 bench under-predicts the server path by the same mechanism as C2) | `doc/runs/v2mem32_bench.json` |

## 4. Before Generation 2

Nothing here needs a GPU. Order: G1 and G2 first (they decide what Gen 2 is judged on and what it may train on), then
the rest, then the §4.1 loop steps 3-5.

**Fix first (CPU kernels and small code; nothing trains before these):**

1. **G1**: dispatch the staged proxy32 sweep (two Kaggle CPU kernels, 59 models); run the Gate 0.4 reliability on
   proxy-dev-32 with the 32M candidates included; write per-seed proxy-dev-32 A / B into `best.json` and the g32-1c
   record; give the judge the proxy-set parameter and a test. Until this lands, no selection claim for 32M rests on
   a proxy number.
2. **G2**: the §1.1 amendment striking the reserved sources, a `RESERVED_SOURCES` list enforced by the mix builder and
   the candidate runner, and the `--extra proxy_dev_32` overlap scan on every 32M mix. The 100k mix build (§11 step 2)
   waits for this.
3. **G3 / G4 / G5**: write `research/v2-32m/noise_floor.json` from the four baseline seeds; decide the promotion rule
   (2 x SE per §1, or the seed floor per the code) and the absolute injection rule, and put both in the Gen 2
   amendment with numbers (2 x SE on calib-dev is .7 pt; the floor rule gives 1.0 pt; injection: no seed over .40,
   recipe mean <= .166, per-seed minimum wording recall reported). Judge Gen 2 with the script, not by hand.
4. **G6**: tier-aware cpujob, then the replay of the g32-1-lr12e5 release at 1,536 tokens (K 20 / 64) through the
   server on a Kaggle CPU kernel; `rss_replay_peak_mb` into `best.json`; the INT8 / embed8 agreement gate on the same
   release (§0.3 says it needs a trained checkpoint: this is the first one).
5. **G7 / G8 / G9 / G10**: tier-derived defaults with a `best["tier"]` assertion; the §7 row and the balanced-accuracy
   yes/no reading in the record; execution-log entries, `FAILURE_MODES.md`, ledger rows, the length probe; complete
   the downloads.

**What the evidence says about the Gen 2 design (§4.1 step 4), for the engineer, not a decision:**

- *The scale step is real and larger than predicted*: +4.0 pt calib-dev over the 17M g20 recipe on the same data,
  render and auxiliary terms (every lr arm cleared the 17M .762 ceiling), JevBench +7 pt (easy .891 vs .729, original
  .448 vs .417, hard .322 vs .261). The refuting pattern ("the ceiling is recipe / data-bound") is refuted: capacity
  was binding at 17M. The target arithmetic now needs 24 more correct of 231 (110.8 -> 135): at hard .32 that is
  E+O 99 of 120 (.825) against .625 today, i.e. the gap is still on the easy + original files, where §1.1's blocks aim.
- *The chosen lr is the top of the grid* (flagged in the record). One cheap, informative Gen 2 arm is lr 1.6e-4 or
  2e-4 x 4 seeds on the same data (the 17M F11 / F12 failure modes started at >= 2e-4 at 17M; the 32M injection seeds
  at 1.2e-4 already spread .02-.30, so the injection rule of G5 must be in place before an lr above it is judged).
- *Noise*: 4 seeds per decided arm; the calib-dev SD .007 makes a 1 pt effect resolvable with 4 seeds, not with 2.
- *Memory*: nothing in Gen 1 measured the roadmap's own gate; the replay number (G6) should exist before a Gen 2
  candidate changes the render or the length.

## 5. Counts

Critical 0, High 2 (G1, G2), Medium 4 (G3, G4, G5, G6), Low 4 (G7, G8, G9, G10).
