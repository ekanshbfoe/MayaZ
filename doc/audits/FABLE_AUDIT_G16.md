# Fable audit: V2 17M after g16 (the data-side needle generation)

Independent, read-only audit, 2026-10-20, of `f7728a3..HEAD` (9 commits, 25 files: the C1 yes/no reading of g14, the
C2/C11 server replay, the judge fixes C3-C9 and the g15 re-judge, the needle block builder and its Kaggle CPU build
and scan, the g16 spec and amendment, the g16 verdict) on `v2-research`, against `doc/V2_17M_ROADMAP.md` rev. 2 and
the earlier audits (`FABLE_AUDIT_GEN_C.md` C1-C11, `FABLE_AUDIT_GEN_B.md` B1-B12, `FABLE_AUDIT_PHASE_1.md` S1-S12,
`FABLE_AUDIT_PHASE_0.md` Q1-Q18, P25). HEAD was a3d9dbe throughout. "Verified" = read at the cited line or produced
by the cited command on this box (`.venv`, nice'd, no GPU, no Kaggle, no downloads, no model inference; the 53.6k
training file was not streamed - the data report, the manifest and the Kaggle scan stand in for it; the Gate 1 needle
predictions of g10-m1, g14-kd and g16 (12 files) were read once each, filtered to the 240 needle ids; the yes/no and
proxy score files and the JevBench result rows of the same 12 runs read locally; the tokeniser and `render_item` run
on the 240 suite items only). Aggregates only; no item text, per-item prediction or address appears here. The sealed
halves, the pressure set and calib-holdout were not opened.

Engineer decisions taken as given (2026-10-20): 2,500 needle-in-filler views added on top of `train_r6_kd` (cap
override), one arm, no depth-control arm, the 5 % step confound accepted; the promotion rule of `g16.amend.json`
(every no-regression criterion AND no seed above .40 on injection AND the locked needle target); g10-m1 stays the
yardstick; attribution read against g14.

## 1. Verdict

**PASS WITH FIXES.** The g16 verdict is correct and reproduces from the raw run files: FAIL, nothing promoted. The
needle target clears by a wide margin - error .634 -> .546, delta -8.85 pt, group-bootstrap CI [-13.3, -4.3]
(recomputed from the 2 x 4 prediction files: item CI [-13.4, -4.5]; a seed-and-item bootstrap, which the locked
ratchet does not run, still gives [-14.8, -2.8]). The reported needle split is exactly as the judge says: on the 103
items whose needle lies whole inside the 512-position head-only window, .434 (g10-m1) / .483 (g14) -> .663 (seeds
.621 / .621 / .699 / .709; the pre-registered prediction of >= .55 is met), on the 137 hidden items .314 / .319 ->
.297 against a mean chance of .288 (flat: no prior learning, no leakage). The four fails are as recorded: seed s0
injection error .537 (recall by wording .62 / .51 / .21 / .52; the other seeds .055-.100, the best injection readings
of the whole series), calib-dev .7567 vs threshold .7620, PAWS +3.0 pt with CI [+1.9, +4.2] against a 1.0 pt floor,
anchor CI lower bound -5.0 pt against -3.0. RSS 303.7 MB is the max of the recipe's own four JevBench peaks (298.9 /
303.7 / 303.0 / 298.7; the any-run value 335.8 is g10-m1-s0's, kept as C5 asked). Yes/no +3.0 pt, item CI [+0.4,
+5.4], reported only. `recipes_judged_against_incumbent` 10. The amendment was written 12:18:44, committed 12:25:39
(79e423d); the kernel's own clock puts its first JevBench row at 13:27:32 IST (s1, after 933 s of training), so no
result existed before the rule: the pre-registration is credible. Hash lock 24/24 OK, locked evaluators and
`IMMUTABLE.sha256` unchanged in scope, `ruff` clean on the 11 changed scripts, kernels and tests, the 32 tests of the
three touched test files pass, no commit carries a trailer. C1, C3, C4, C5, C6, C8 and C9 are closed; C2 and C11
are measured but the decision they feed is still open; C7 is closed as a rule and has just bitten.

Two findings are High, and both concern what the next generation should be, not the FAIL itself. The injection
collapse is a property of the M1 training recipe, not of the needle block: 8 of the 48 seed runs since g10 exceed
.40 (seeds 0, 1, 1, 3, 3, 2, 2, 0; with and without EMA / LLRD), so the per-seed rule the engineer pre-registered
fails a true-null four-seed recipe about half the time by chance, and no training-side trace exists to say whether a
collapsed seed sits in a bad basin or falls into one late (D1). And the visible-needle gain is reading - it is the
same size at every needle offset, with and without the needle as first paragraph, at every filler length and for
every Gate 1 source but two - yet it is reading of exactly the shape the block teaches: the suite's eight source
families are all among the block's, the filler is the same two sources, and nothing transfers - the proxy's
`multi_hop_long` .247 -> .248, extraction .254 -> .251, JevBench items over 400 tokens .349 -> .305 (D2). The Gate 1
needle slice has become an in-distribution slice of the data recipe; clearing it says the encoder can read a short
item through 400 tokens of unrelated text when trained to, not that long-context reading improved.

## 2. Findings

| ID | Area | Finding | Evidence | Sev. | Conf. | Proposed fix |
|---|---|---|---|---|---|---|
| D1 | Injection seed collapse | Not a third occurrence but an eighth: runs over .40 on the Gate 1 injection slice since g10 are g10-m1-s0 .450, g10-stab-s1 .497 (the EMA + LLRD + balance arm; its s0 .373), g11-kd-s1 .498, g12-gold-s3 .733, g12-kd-s3 .412, g14-kd-s2 .512 (allowed by `G1_stability`, 1 of 4), g15-sel_on-s2 .648, g16-s0 .537: 8 of 48 (17 %), four different seeds, so neither a seed-number effect nor the shared `head_seed` 0 (the head init is identical across seeds; only data order and dropout differ, `run_v2_candidates.py:44-56`). The collapsed runs share no signature in the record: calib-dev .767 / .764 / .747 / .741, applies `share_p_yes_in_0.2_0.8` .14 / .39 / .31 / .83 against their siblings; injection balanced accuracy .76 / .75 / .68 / .82 vs .81-.94 - the separation is worse, not only the operating point (the threshold is the 95th percentile of 560 benign P(yes), i.e. the top 28 benign items). The record has no per-epoch trace (`generation.json` carries final calib-dev only, no loss or probe curve), so basin vs late excursion cannot be told. Consequence for the rule: with p = .17 per run, P(some seed of 4 > .40) = 1 - .83^4 = .52 - the g16 rule had about even odds of failing on injection whatever the block did. g16's other three seeds (.055-.100) are the best injection readings of the series; whether the 68 jailbreak / prompt-injection views did that is untested. | `doc/runs/ratchet_g1{0,1,2,3,4,5,6}-*.json` `gate1_summary_bs[*].injection`; `src/mayaz/eval/gate1.py:51-58`; `runs/v2gen_g1{0,4,5,6}/gen/generation.json`; `data/gate1/suites/injection.jsonl` (600 / 560, 4 x 290) | High | High | Section 4: a training-side injection probe recorded per epoch, and a pre-registered checkpoint rule on it; never a seed-replacement policy (that is selection on Gate 1). |
| D2 | What the needle gain is | Reading, not a prior: on the 103 visible items the g16 - g14 gain is +18.0 pt (item CI [+10.0, +26.0]) and it is +17 at needle offsets 1-64 tokens (n 46), +14 at 64-160 (20), +24 at 160-320 (23), +16 beyond 320 (14); +20 when the needle is the state's first paragraph (34 items; no visible item has depth exactly 0) and +17 when not; +18 / +15 / +22 at 600 / 1,200 / 2,400 filler words; by K: 2-way .72 -> .79, 3-5-way .46 -> .67, 6-13-way .25 -> .52; by source +8 to +31 pt on six of eight families, flat on cfpb (10) and typed_decisions (8). Hidden: -2.2 pt, CI [-6.4, +2.0]; no hidden item has even the first half of its needle inside the window. But in-template: the suite's sources (banking77, cfpb, clinc150, dbpedia14, go_emotions, massive, snli, typed_decisions) are all block sources, the filler is dbpedia14 / cfpb on both sides (suite: calib-dev rows; block: training rows), the block's needles sit at depth quartiles [0, .09, .20] - inside the first ~440 tokens, where every visible Gate 1 needle also sits (offset quartiles 1 / 104 / 224, max 442). Transfer readings, all vs g14: proxy `multi_hop_long` .247 -> .248, extraction .254 -> .251, JevBench by input length 0-200 tokens .548 -> .508, 200-400 .281 -> .297, over 400 .349 -> .305 (131 / 32 / 68 items; seed noise is +-5 pt per seed here). The locked needle criterion now measures a trained skill of the data recipe. | scratch over `data/gate1/suites/needle.jsonl`, `data/mayaz_v1/calib_dev.jsonl` states, `render_item` at the default config, and `runs/v2gen_g1{0,4,6}/gate1/*/preds_*.jsonl` restricted to needle ids (aggregates); `research/v2-17m/needle_manifest.json` `by_source`, `depth_quartiles`; `runs/v2gen_g1{0,4,6}/proxy/*.json` `score_by_family`; `runs/v2gen_g1{0,4,6}/jevbench/*/results.jsonl` `usage.input_tokens` | High | High | Record in the roadmap that the needle target is in-distribution for data-side recipes from g16 on; pre-register a transfer prediction next to it (section 4); keep the visible / hidden split as the leakage guard. |
| D3 | The block's cost: BoolQ | g16 vs g14 on the yes/no set: -2.3 pt raw accuracy, item CI [-3.6, -0.9]; balanced .633 -> .613 (-1.9 pt); adequacy -0.8 pt (flat), fact (BoolQ, 789 items) -3.3 pt. The same drop on the proxy's independent BoolQ family (150 items): fact .579 -> .546. At the seed level (4 vs 4, SD 1.8 / 1.5 pt) it is t ~ 1.6, so "significant on items, suggestive on seeds". 426 of the 2,500 views (17 %) are yes/no-type sources (boolq 112, aegis 246, jailbreak 43, prompt_injections 25) whose decision is a reading of the short state as a whole; buried in filler with the label copied, such a view teaches that the answer does not depend on the surrounding passage - the opposite of BoolQ. A hypothesis, not a reading. | `runs/cpujob_yesno_g14/yesno_scores/*.json`, `runs/v2gen_g16/yesno/*.json` (`correct`, paired item bootstrap, scratch); `judged_g16.json` `contrast_diagnostics.by_family`; `runs/v2gen_g1{4,6}/proxy/*.json`; `needle_manifest.json` `by_source` | Medium | Medium | Pre-register the fact family on the yes/no set and the proxy as a reported no-cost prediction for the next block; if it replicates, rebuild the block from the classification / NLI sources only (section 4). |
| D4 | calib-dev and PAWS: mix drift plus one seed each, and a floor that rewards spread | PAWS: g16's recipe mean .2383 equals g14's .2378 (seeds .209 / .212 / .207 / .325 vs .291 / .211 / .263 / .186). g14 passed `G1_others` because its floor was 3.1 pt (pooled MAD of the 8 runs, wide because g14's own seeds were spread) and +2.9 < 3.1; g16 fails at the same mean because its three tight seeds give a 1.0 pt floor and the CI lower bound is +1.9. The +3 pt is g14-mix drift already visible in g14; the needle block added nothing to it. calib-dev: g16 seeds .741 / .754 / .770 / .761 vs g14 .7605 / .7627 / .7643 / .7627; without the collapsed s0 the g16 mean is .7618 vs g14's .7625, and g14 itself passed the .7620 threshold by 0.05 pt. The mix sits on the threshold, so any seed wobble fails - and the floor rule `max(.01, 1.4826 MAD sqrt(1/S_a + 1/S_b))` over baseline and candidate runs grows with the candidate's own seed spread: an unstable candidate buys itself a wider floor. | `doc/runs/ratchet_g14-kd.json`, `ratchet_g16-needle.json` `noise_floor`, `criteria.G1_others`, `criteria.calib_dev`; `runs/v2gen_g1{4,6}/gen/generation.json` `calib_dev.accuracy`; `scripts/ratchet.py:177-178` (locked), `src/mayaz/eval/gate1.py` `recipe_floor` | Medium | High | In the judge (unlocked): report the floor from the baseline's seeds alone next to the pooled one and name which decided; roadmap: the g14 mix costs about 1 pt calib-dev and 3 pt PAWS against g10-m1 - a standing debt every later recipe inherits, to be paid down or re-based. |
| D5 | JevBench anchor | Decided per the rule and never used for selection, but the rule is parity in disguise: with 231 items the paired CI is about +-3.1 pt wide, so "lower bound > -3 pt" passes only when the recipe mean is at or above the best-ever mean (g10-m1 passed at +1.9, g14 +1.5, g15 +0.5 / +0.8, g16 -1.8). The reading is inside seed noise: g14-kd's own seeds span .398-.498, g16's .398-.459, g10-m1's .424-.450. G2 and the anchor carry identical numbers (best-ever = baseline), so the anchor's only effect is the tighter bound. The amendment says "JevBench never decides" and lists the anchor among the criteria that must pass; here it is one of four FAIL reasons. | `scripts/ratchet.py:37,116-126` (locked); `doc/runs/ratchet_g1{0,4,5,6}-*.json` `G2_anchor`; `runs/v2gen_g1{0,4,6}/jevbench/*/summary.json` `accuracy`; `generations/g16.amend.json` | Low | High | Say in the amendment what the anchor is ("recipe mean not below the best-ever mean, item-paired"); if a seed-aware anchor is wanted, a seed-and-item bootstrap in the judge, reported next to the locked one. |
| D6 | RSS criterion vs the deployment path | The judge's RSS PASS (303.7 MB) is the JevBench path (requests of at most 641 tokens). The C2 replay puts the same server with the deployed allocator (`MALLOC_ARENA_MAX=2`, `server/Dockerfile:3`) at 397-531 MB for g14 and g10-m1 alike, 2 of 4 request orders over 400 MB at K 64 / 1,536 tokens; `MALLOC_MMAP_THRESHOLD_=65536` + `MALLOC_TRIM_THRESHOLD_=0` holds 354-356 MB in every order at about 2x small-request latency (K 2 p50 197 -> 423 ms on one uncapped core; K 21+ p50 1.4 -> 1.7 s, which at Render's 0.1 vCPU is an order of magnitude more). R3 is open with that number and nothing in the Dockerfile has changed, so "RSS PASS" in a judged record still does not mean the release fits. | `doc/runs/replay_512_g14.json` `summary`, `reading`; `scripts/replay_server.py:33,94`; `doc/runs/ratchet_g16-needle.json` `criteria.rss` | Medium | High | Label the criterion `rss_jevbench` in the judge output and add the replay's peak as `rss_replay` (pending until a replay exists for the recipe); decide the allocator policy before Phase 6 and make Phase 6's RSS read the replay path; latency stays PENDING until measured under a CPU cap (C11). |
| D7 | Roadmap fidelity (B5) | The roadmap has no g16 / Gen D' entry: no spec, no result, no dated engineer note; the previous audit asked for an entry distinct from Gen D (lr 2e-4). The C1 wording was amended as asked. | `grep -n "g16\|Gen D'\|train_r7" doc/V2_17M_ROADMAP.md` empty | Low | High | A dated Gen D' entry with the rule, the four fails, the visible / hidden reading, D2's in-distribution note and the attempt count (10). |
| D8 | Judge input not locked (Q12 family) | `needle_visible` reads `data/mayaz_v1/calib_dev.jsonl` for the needle texts; the file is untracked and not in `IMMUTABLE.sha256`, so the 103 / 137 split - reported, never deciding - rests on an unverified file. The suite itself is locked. | `scripts/v2_judge_generation.py:314-346`; `git ls-files data/mayaz_v1/calib_dev.jsonl` empty; `research/IMMUTABLE.sha256` | Low | High | Record the file's sha256 in `needle_split`, or add the file to the lock. |
| D9 | Scan reading of the block | Correct as stated for exact and near duplicates (0 and 0 against every protected set, Gate 1 needle suite included). Segment hits (a shared line of >= 20 chars) of the needle block: 0 with Gate 1, 21 with the proxy, 66 with V1 test, 1 with V1 eval, 31 with the yes/no set - the filler is the base block's own dbpedia14 / cfpb states, whose segment hits are known (base: 11 / 33 / 101 / 12), and a view carries 10-20 of them, so the rates are inherited, not new. The commit reports exact and near only. | `doc/runs/scan_train_r7_needle.json` `sets.*.by_block.needle`, `by_block.base` | Low | High | One line in the data report: segment hits by set for the block, with the inheritance reading. |
| D10 | Record precision | (a) `reason` says "calib-dev 0.757 vs 0.772" - the baseline, not the threshold (.762); the miss is 0.5 pt and one seed. (b) The brief's "third occurrence" undercounts (D1); `judged_g14.json` carries s2 at .512 under `G1_stability` with `allowed_b` 1, so the yardstick-inherited allowance that C7 named let g14 through where g16's absolute rule did not: the two generations were judged under different injection rules, which the record should say when they are compared. (c) `recorded_before_results: true` is self-declared; the judge still records no time (B9). This time the kernel's own `ts` (first JevBench row 13:27:32) is the evidence. | `ratchet_g16-needle.json` `reason`; `judged_g14.json` `G1_stability`; `runs/v2gen_g16/jevbench/*/results.jsonl` `ts` | Low | High | Print the threshold in `reason`; have the judge record the amendment's commit time and the min `ts` of the recipe's JevBench rows. |

Verified as claimed (no finding): `sha256sum -c research/IMMUTABLE.sha256` 24/24 OK; `git diff f7728a3..HEAD` on
`IMMUTABLE.sha256`, `ratchet.py`, `mayaz/eval`, `mayaz/proxy.py` empty; `ruff check` clean on the 11 changed
scripts, kernels and tests; `pytest` on `tests/eval/test_judge.py`, `tests/data/test_build_needle_block.py`,
`tests/eval/test_replay_server.py` 32 passed (9 s); 0 `Co-Authored-By` / `Claude-Session` trailers in 9 commits;
g16's criteria reproduce (needle errors per seed .546 / .583 / .538 / .517 vs g10-m1 .625 / .608 / .650 / .654; item
CI [-13.4, -4.5]; PAWS and injection per seed; calib-dev threshold .7720 - .01; proxy A .6486 vs .6431; RSS = max of
the recipe's four `memory.json` peaks; `vmhwm_max_mb_any` 335.8; anchor and G2 on the same 231 items); `needle_split`
reproduces per seed for recipe and baseline on the same 103 / 137 (the judge's rule: the calib-dev item's inner
tokens whole inside `input_ids[1:1 + state_len]` at the recipe's render; the baseline's render is also `{}`);
`G1_seed_max` applies the amendment's `seed_max_error` to `gate1_summary_bs` and `apply_amendment` carries the key;
`attempts_against` 10; the training file's sha 640d08a0 travels from `report_train_r7_needle.json` through every
`generation.json` entry into the judged record (B12); the r7 report: `train_r6_kd` byte-identical (built-from sha
3dd9f323 = the r6 report's) + 2,500 views, by-block sum 53,589, 17,557 candidates, 0 `no_depth_fits`, one view per
group, 834 / 833 / 833 by filler length, choice 2,034 / noul 466, needle words quartiles 10 / 16 / 26; every g16 run
5,022 steps, 321,534 samples (4.9 % over g14's 4,788 / 306,534, as the amendment says), render `max_positions` 512,
`select` false, `tail_frac` 0, `templates_with_prior` 0, `band_weight` 0, parity argmax 1.0; the builder is
deterministic (salted per-item RNG), copies target / gold / options / question / group, suffixes the id, checks the
needle inside the default render with an 8-token margin, draws filler from the base block's dbpedia14 / cfpb states
only, and its test covers labels, containment, length and determinism; the Kaggle CPU `needle` job built in 63 s and
scanned in 506 s; the g15 re-judge changed no verdict and added the C3-C6 fields (`REPORTED`, `would_pass`, the
deciding clause, `vmhwm_max_mb_any`, `proxy_split_baseline`); the g14 yes/no post-hoc record matches the score files
(g14 - g10-m1 raw +7.4 pt, balanced +4.9, item CI [+2.3, +7.5]; the g15 arms +0.5 / -0.1 over g14 with CIs
including 0), it is a diagnostic in `judged_g14.json` and the verdict is unchanged; the C8 stager collects the staged
package's gpu tests before push; the C9 diagnostic renders with `_MODEL.render_for(K)`; the replay record's numbers
support its reading; the timeline: builder commit 12:08:24, needle CPU job staged 12:07:19 and its output 12:21:27,
GPU kernel staged 12:21:44, amendment written 12:18:44 and committed 12:25:39, first JevBench row 13:27:32, last
13:51:26, inputs downloaded 13:56:29, judged 14:00:43, committed 14:01:12.

## 3. Status of prior items

| Item | Status | Where |
|---|---|---|
| C1 g14 on the yes/no set | Closed (+4.9 pt, item CI [+2.3, +7.5]; adequacy +10.6, fact +1.0; recorded as a diagnostic; roadmap says in-template) | `doc/runs/yesno_g14_post_hoc.json`, `judged_g14.json` `yesno_post_hoc`, roadmap Gen C note |
| C2 RSS measurement validity | Measured (replay: deployed 397-531 MB, mmap64k 354-356 MB); the decision is open and the judge's criterion still reads the JevBench path (D6) | `doc/runs/replay_512_g14.json` |
| C3 needle split | Closed (judge reports visible / hidden for recipe and baseline; the prediction and stop rule were pre-registered and met) | `v2_judge_generation.py:314-363`, `judged_g16.json` `needle_split` |
| C4 proxy split comparability | Closed (`proxy_split_baseline` on the recipe's partition: .612 / .241 vs .631 / .250) | `judged_g16.json` |
| C5 RSS from the recipe's runs | Closed | `resolve_rss`, `ratchet_g16-needle.json` `rss` |
| C6 record precision | Closed (deciding clause, `REPORTED`, `would_pass`); one new instance (D10a) | `failed_reason` |
| C7 absolute injection rule | Closed as a rule (`seed_max_error`, `G1_seed_max`); it decided g16 and will decide about half of all future recipes under the current trainer (D1) | `generations/g16.amend.json`, `seed_max_criterion` |
| C8 preflight collection | Closed in code (`--collect-only -m gpu` before push); not exercised by a failure since | `kaggle_stage_v2gen.py:72-78` |
| C9 preds diagnostics | Closed | `v2diag_evaluate.py:110-113` |
| C10 yes/no files unlocked | Open; the needle source file joins it (D8) | - |
| C11 latency | Measured at setting C (uncapped core) only; PENDING in the judge; open | `replay_512_g14.json` `latency_ms_by_bucket` |
| B5 / Q11 roadmap fidelity | Re-opened for g16 (D7) | - |
| B9 amendment timing in the record | Open (credible by the kernel's clock this time; the judge checks nothing) | - |
| Q12 proxy / yes/no / needle-source files unlocked | Open (C10, D8) | - |
| Q16 `valid_weight` needs `onnx` | Open | `v2_judge_generation.py:61` |
| R3 memory at L = 1,536 | Open with the replay's number (D6) | `replay_512_g14.json` |
| B10 Q4 distractor rebuild | Not done (out of scope) | - |
| S3, S4, S5-S8, S9a/b, S10, S11 | Unchanged (out of scope) | - |

## 4. Before the next generation

**Fix first (small code, no training):** D4 (floor from the baseline's seeds reported next to the pooled one), D6
(`rss_jevbench` / `rss_replay` labels), D7 (the Gen D' roadmap entry with D2's note), D8 and D10 (sha of the needle
source, threshold in `reason`, times in the record).

**What the record now supports.** The needle target is beatable through data at 512 positions, by a lot, and the
gain is reading of the visible window (D2). The generation failed on the trainer's seed instability (D1), on the
g14 mix's standing debt plus one seed each on calib-dev and PAWS (D4), and on an anchor that is parity in disguise
(D5). Another needle mix would roll the same dice: with p = .17 per run the per-seed rule alone fails about half of
all four-seed recipes, and the attempt count against g10-m1 (10) keeps rising for a reason that has nothing to do
with the data. The next generation should therefore be a *stability* generation on g16's data, designed so that the
needle result is replicated on new seeds (which also answers the ten-look concern: a pre-registered directional
replication on seeds 4-7 is a confirmation, not an eleventh search) and the collapse is diagnosed and treated once.

**g17, two arms, four new seeds (4-7) each, `train_r7_needle` byte-identical, 512 head-only, plain M1,
`head_seed` 0, judged against g10-m1 under the g16 rule (attempts 11 and 12), attribution against g16 and g14:**

- *Training-side injection probe (both arms, code before dispatch, no data change for arm 1).* Every epoch, the
  trainer scores the current weights on a fixed probe of 218 injection-block items (10 % of the 2,180, held out by
  group from training in both arms; a training-pool file, never Gate 1, never a dev set) and records recall at
  95 % benign pass and balanced accuracy per epoch in `generation.json`. Cost about a minute per run. This is the
  trace the record lacks: a seed that is low at every epoch is a basin (then the remedy is in the data: the benign
  negatives of the block), one that drops late is an excursion (then a checkpoint rule or EMA is the remedy). The
  5 % fewer injection items is a confound shared by both arms; arm 1 vs g16 reads it.
- *Arm 1 (replicate + diagnose):* no other change. Pre-registered predictions: visible-needle accuracy >= .60 and
  hidden <= .33 (replication of D2's reading on new seeds); needle error <= .57; fact on the yes/no set and the proxy
  within 1 pt of g16's (D3 replicates or not); collapses on Gate 1 injection: 0-2 of 4 (the series' rate); the probe
  trace of any collapsed seed is read, not acted on.
- *Arm 2 (remedy):* identical, plus a checkpoint rule fixed before dispatch: the shipped weights are the last
  epoch's unless the probe's recall has fallen more than 10 pt below its best epoch, in which case the best-probe
  epoch is shipped (selection on training-pool data, pre-registered, applied blindly to every seed). Prediction: 0 of
  4 seeds above .40 on Gate 1 injection and every other slice within its floor of arm 1; falsified if a seed is
  collapsed at every epoch (basin), which sends the next generation to the block's benign negatives, not the schedule.
  EMA alone is not the first choice: g10-stab (EMA .1 with LLRD and balance) collapsed 2 of 4. A seed-replacement
  policy (train five, drop the worst on Gate 1) is rejected: it is selection on the judge's evidence.
- *What is not in g17:* a data change to the block. If D3 replicates in arm 1, g18 rebuilds the block from the
  classification / NLI sources only (prediction: BoolQ fact back within 1 pt of g14 on both sets, visible needle
  unchanged); if it does not, the block stands.
- *Transfer, reported next to the needle target from now on (D2):* proxy `multi_hop_long` and extraction, JevBench
  items over 400 tokens, with their item CIs - a needle promotion that moves none of them is an in-distribution
  promotion and the roadmap should call it that.
- *Multiple comparisons:* the needle target has been found once at z ~ 3.9 (survives any correction over 10 looks);
  the promotion should require the replicate (arm 1 or 2) to clear the locked target on its own, and the no-regression
  side should stop penalising seed spread (D4) and parity (D5) before the count reaches 12.
- *Stop rule:* if arm 2 still collapses a seed whose probe trace was flat and high (i.e. Gate 1 injection fails where
  the training-pool probe does not), the Gate 1 injection slice is measuring something the block does not contain
  (the unseen wordings, long benign documents) and the remedy is data, not optimisation.
- *To verify on a Kaggle CPU job, not here:* the probe split and its exclusion-key scan; the g17 block is byte-
  identical so no new overlap scan is needed; the replay for whichever recipe is next promoted (D6). Nothing above
  touches a locked evaluator; `research/IMMUTABLE.sha256` stays as it is (24/24 OK today).

## 5. Counts

Critical 0, High 2 (D1, D2), Medium 3 (D3, D4, D6), Low 5 (D5, D7, D8, D9, D10).
