# Fable audit: 32M Phase 1 mix (train_r10_mix100k) before Generation 2

Independent, read-only audit, 2026-10-31, of the 32M training mix `runs/cpujob_32_mix32/mix32/train_r10_mix100k.jsonl`
(98,388 items, sha256 `58f51d40…`), its builder (`scripts/build_mix32.py` at HEAD dd295cb, `src/mayaz/data/v2mix.py`,
`scripts/build_paws_pairs.py`, `src/mayaz/data/sources.py`), its build and scan reports, and the uncommitted Generation 2
pre-registration (`research/v2-32m/generations/g32-2*.json`), against `doc/V2_32M_ROADMAP.md` §1.1 / §1.3 / §3 and the
mandate's measurement-integrity rules. "Verified" = read at the cited line or produced on this box (`.venv`, `nice -n 15`,
no GPU, no Kaggle, no model inference): the 98,388-line file was streamed twice and r9 once; every protected set listed in
the brief was indexed (exact, alnum-normalised exact, >= 20-char segments, BoolQ questions, HelpSteer2 prompts; MinHash .6
for proxy-dev-32 and the yes/no dev set). Aggregates only; no item text appears here. The scratch script and its output
are in the session scratchpad (`audit_mix32.py`, `audit_mix32.json`, `audit_followup.py`), not in the repo.

Engineer decisions taken as given: the 32M mandate (ANLI / MNLI admitted, `releasable: false`; measurement-integrity
rules binding), the reserved sources, the g32-2 scope (one change: the training file; two 2xT4 kernels), the 2 x SE rule.

## 1. Verdict

**FAIL (two blockers, both cheap to fix; re-audit of the fixed artefacts is a read of two JSON files).**

What is fine and is not repeated below: the first 57,388 lines are byte-identical to `train_r9_nodrop.jsonl` (0 mismatching
lines, r9 has no further lines); 41,000 new items, 0 duplicate ids, every item has gold in its options, target summing to 1,
target keys equal to its option keys; no reserved source (`RESERVED_SOURCES`) appears; 0 exact / segment / near hits of any
new block against Gate 1, the 17M proxy, calib-dev (all three copies), the V1 test split (= holdout-32, sha-verified in the
G32-1 audit), proxy-dev-32 A / B, the yes/no dev set and JevBench public, which reproduces the Kaggle scan; the yes/no
blocks are exactly 50 / 50 per source; every PAWS pair is intact (2,000 cgroups of size 2, both golds); the MuSiQue
options are all spans of the state (3,000 / 3,000) and the gold position is uniform (725-778 per slot); the serving-side
changes since the baseline dispatch (P1 allocator, 512-position pin, dynamic cap off) touch no training or evaluator code
(`git diff c82458e..HEAD` on `src/mayaz/{train,model,export,eval}`, `items.py`, the four evaluator scripts: empty), so the
one-change claim holds on the code path.

## 2. Findings

### P1-1 (blocker) 158 new items are rows of the 17M calib-holdout

**Evidence.** `data/mayaz_v2/calib_holdout.jsonl` (1,223 items; byte-identical to `data/mayaz_v1/calib_holdout.jsonl`)
is not in the overlap index of either the builder or the scan: `scripts/scan_train_overlap.py:38-46` (`protected()`) lists
Gate 1, the 17M proxy, both calib-dev copies, V1 test, V1 eval and JevBench, and the module docstring says "Calib-holdout
is not scanned (sealed until Phase 6)"; `build_mix32.Protected` reuses that list plus the `--extra` sets
(`scripts/kaggle_stage_cpujob.py:275`: proxy-dev-32 and the yes/no set). The new blocks draw from the HF train splits,
which is where V1 carved calib-dev / calib-holdout / test from, and only r9's `meta.row_id`s are excluded
(`build_mix32.py:140`). Computed here: 158 new items share a normalised state with a calib-holdout item - intent32
banking77 41, clinc150 14, massive 29; yesno32 boolq 74 (57 also share the BoolQ question) - 140 of them with the same
`row_id` and 151 with the same gold. The r9 base has 0 such items. The mandate lists calib-holdout among the sets
"nothing is ever trained on" (roadmap "Still binding"), and the brief's protected list names `data/mayaz_v2/calib_*.jsonl`.
Calib-holdout is spent (no 32M decision reads it: `grep calib_holdout` in the judge / ratchet / stager finds only a comment),
so this does not bias Gen 2's selection, but it is a protected-set leak under the binding rule and it would make the 17M
champion's calib-holdout reading incomparable with any later 32M reading on that set.

**Fix.** Add `data/mayaz_v2/calib_holdout.jsonl` (and `data/mayaz_v1/calib.jsonl`, whose 1,586 states hold both halves)
to `scan_train_overlap.protected()` as `v2_calib_holdout` (counts only; the set was opened at the 17M close, so indexing it
is not an unsealing - record that in the docstring), and exclude every V1 item file's `row_id` (train, calib, test) in
`build_mix32` next to `used_rows`; rebuild on the Kaggle CPU job (the pools have spare: BoolQ had 1,670 clean no-answers for
1,500, and at most 37 of the 74 BoolQ hits are no-answers; intent pools are whole). Re-run the scan; the data report must
show `v2_calib_holdout: exact 0` for every block. Do not hand-strip the 158 items: the block sizes, the sha and the
report would no longer come from one build.

### P1-2 (blocker) multi_hop_long stays in the selection score although musique32 is built by the proxy family's own generator

**Evidence.** proxy-dev-32's `multi_hop_long` family (73 of half A's 361 selection items) is built by
`v2mix.musique_options` over 2Wiki rows laid out in the MuSiQue format (`scripts/build_proxy_dev_32.py:15,204-227`:
"2WikiMultihopQA row -> the MuSiQue layout musique_options reads"): K = 4, keys `a0..a3`, state = `title: paragraph`
blocks, in-text span distractors with title parity, bridge questions. musique32 is the same generator on MuSiQue train
(`v2mix.musique_block`): 3,000 items, K = 4, 20 paragraphs, identical option construction (verified: 3,000 / 3,000 options
are spans of the state, gold slot uniform). Fable B10 (`v2_judge_generation.py:336-339`) excludes "a selection family built
by the same generator as a training block" for the generation in which any side trains on it; the 17M precedent is g11
(proxy A +8 pt from multi_hop_long alone, JevBench flat). `tiers.PROXY_SETS["mayaz-32m"]["family_train_block"]` is `{}`
with the reasoning "every proxy-dev-32 source is reserved eval-only, so no training block can hold one"
(`src/mayaz/tiers.py:24-27`, commit 0f18c8c) - that keys the exclusion on the source, while B10 keys it on the generator.
The baseline reads this family at chance: .247 / .240 / .300 / .287 (K = 4) on the 4 seeds
(`runs/proxy32_scores/g32-1-lr12e5-s*.json`), so a block that teaches the format alone can lift it by tens of points:
+30 pt on 73 of 361 items is +6 pt on the selection score against a promotion threshold of about +1.2 pt
(`g32-2.amend.json` `selection_rule.promotion`). The amendment pre-registers the opposite
(`selection_rule.multi_hop`: "proxy-dev-32 multi-hop items come from 2Wiki, so the family stays"), so under the current
spec a format effect would be read as the predicted "+1.2 pt from intent / NLI / adequacy coverage" and promote the mix.

**Fix.** Before dispatch: `family_train_block: {"multi_hop_long": "musique32"}` for `mayaz-32m` in `tiers.py` (the judge's
`excluded_families` reads block names from both train reports, so the family leaves the score on both sides for this
generation; the test in `tests/eval/test_judge.py` for the 32M tier changes accordingly); amend `g32-2.amend.json`
`selection_rule.multi_hop` to say so and to add `multi_hop_long` as a reported transfer reading (the judge already emits it
under `transfer`, `v2_judge_generation.py:1035`), and restate the promotion threshold on the 3-family score. Record the
3-family split-half reliability from `doc/runs/gate_0.4_32m.json`'s runs (`proxy_gate.py` on
`runs/proxy32_scores` with the family removed): multi_hop_long is the most reliable family (.967) and the selection
split-half .898 will fall; if it falls under the .8 gate the engineer decides between the reduced score and a proxy-dev-32
multi-hop family rebuilt by a different generator. Both are cheaper than a promotion that g11 already showed to be hollow.

### P1-3 (should-fix) The intent family is partly in-distribution for MASSIVE and the proxy's near-duplicate line sits above it

**Evidence.** proxy-dev-32 intent = HWU64 test (94) + SNIPS test (156). HWU64 is the text ancestor of SLURP / MASSIVE and
56 of the 71 option keys used by the proxy's intent items are MASSIVE labels verbatim; 3,479 of the 3,500 new MASSIVE items
have a gold that is one of those keys (computed here). The builder drops exact and MinHash >= .6 matches only (207 near +
109 exact MASSIVE drops at build); word-set Jaccard of the kept intent32 items against the proxy's intent states: MASSIVE
78 items >= .5, 221 >= .4, 735 >= .3 (CLINC 21 / 97 / 502, MTOP 50 / 149 / 524, Banking77 0 / 9 / 177). The baseline
already reads intent .83-.86 (r9's V1 base holds MASSIVE), so the headroom is about 15 pt on 132 of 361 half-A items.
This is a source-family overlap the roadmap accepted when it kept MASSIVE in the mix; it is not a leak.

**Fix.** Report, do not exclude: add to the amendment that the intent family's delta is read against the SNIPS sub-family
separately (SNIPS shares no label with MASSIVE), and have the judge emit recipe-mean `score_by_family` for both sides
(see P1-7). If the intent gain in Gen 2 is carried by HWU64 items alone, the Gen 3 design treats it as in-distribution.

### P1-4 (should-fix) The ordinal block is not level-balanced; the pre-registration's PAWS and adequacy numbers are wrong

**Evidence.** ordinal32 gold by level: 0: 122, 1: 162, 2: 1,134, 3: 1,319, 4: 1,263 (levels 0-1 are 7 %). Cause: adequacy32
takes 1,000 helpfulness <= 1 responses first (`build_mix32.py:170-172`), `helpsteer2_ordinal_block` then round-robins the
8,000 candidates over what is left, 3,104 of those fall to protected segments (`report… drops.ordinal32/helpsteer2`) and
`take()` keeps the first 4,000 by string-sorted id. The builder's docstring says "level-balanced"; the data report records
no gold distribution for score items (`report()` only reports yes-rates). paws32: the amendment says "267 of 2,000 per gold"
same-bag; the build is 114 per gold (`paws_pairs.same_bag_of_words`; cell supply 74 + 58 groups) - the 267 is the local run
quoted in commit 205069b, before the protected and r9 exclusions. adequacy32: the amendment says "protected-segment drops
took 930 of the candidates"; the build dropped 507 + 3. Minor: 13 (state, question) pairs repeat within the new items
under alnum normalisation (10 intent32, 2 paws32, 1 ordinal32; one pair with disagreeing golds), 4 HelpSteer2 prompts of the
new blocks are in r9's HelpSteer2 block and 2 are in both new HelpSteer2 blocks under normalisation (exact-string exclusion
only), and intent32's targets are not the 0.9 smoothing the docstring promises: `rows_block` smooths over the full label
set and `derive_items` renormalises the option subset, so the 2-option views carry gold .997-.999 (every other block .9).

**Fix.** In the rebuild (P1-1): draw the ordinal block before the adequacy block or reserve a per-level quota, and make
`take()` honour the candidate order per level (or have the report carry `new_gold_by_template` for score items so the
imbalance is at least recorded); correct the amendment's two numbers from the final report; state the intent32 target
sharpness in the report (or smooth after subsetting). The duplicates and prompt leaks are 19 items: note them, no rebuild
for them alone.

### P1-5 (should-fix) Generation 2 cannot be staged or judged from where the mix sits

**Evidence.** `kaggle_stage_v2train.stage_data` copies only `data/mayaz_v2_17m/train*.jsonl` and their
`report_<stem>.json` (`scripts/kaggle_stage_v2train.py:33-38`); `kaggle_stage_v2gen.py:111-113` and the judge's
`train_report` (`v2_judge_generation.py:343-346`, `tiers.DATA_DIR = data/mayaz_v2_17m`) refuse a 32M candidate without
`data/mayaz_v2_17m/report_train_r10_mix100k.json`. The mix and its report are in `runs/cpujob_32_mix32/mix32/` and
`data/mayaz_v2_32m/` (report and scan copied 21:59), not in `data/mayaz_v2_17m/`. Also: the amendment's
"judged as one generation on the merged outputs" of two kernels has no code path - `--by-recipe` takes one `--train-run`
/ `--gate-run` (`v2_judge_generation.py:1112-1121`; only `--baseline` accepts comma-separated runs), and each kernel's
in-kernel `recipe_ratchets()` will write a 2-run ratchet that the judge discards (`candidate_runs != 4`), which is correct
but means the merged judge must run locally. Both would fail loudly (the stager before upload; the smoke candidate at
preflight with status `crashed`), so no GPU is lost, but the dispatch is blocked until fixed.

**Fix.** Place the rebuilt file and report in `data/mayaz_v2_17m/` (hard link is fine) before `--data` staging; give
`--by-recipe` the same comma-separated `--train-run` / `--gate-run` merge as `--baseline` (union of `generation.json`
rows, per-cid folders looked up in their own gate run), or document a one-command merge into one folder before judging.

### P1-6 (should-fix) The pre-registration is uncommitted and one clause is not computed by the judge

**Evidence.** `g32-2.json`, `g32-2a.json`, `g32-2b.json`, `g32-2.amend.json` are untracked (`git status`); the roadmap
(§1 Pre-registration, §4.1 step 5) requires the commit before dispatch and the judge's `record_times` compares the
amendment's commit time with the first JevBench row. Partition clause (e) "a proxy family down > 3 pt" needs recipe-mean
per-family proxy readings on both sides; the judged record carries them only for `multi_hop_long` and `extraction`
(`TRANSFER_FAMILIES`, `v2_judge_generation.py:663-680`), `proxy_split` by source, and per-family contrast deltas only when
a `contrast` is pre-registered. The other clauses are resolvable: promotion_2se (delta, se, threshold), (c) "(+1 SE, +2 SE)"
from the same record, seed_max_error / mean_max_delta (`apply_amendment` carries both, `:760-763`; limit .1658 matches the
prediction), calib-dev floor, Gate 1 floors from `research/v2-32m/noise_floor.json`, the JevBench anchor from
`best.json.anchor_jev`. The refuting pattern (within 1 SE on proxy A and 1 seed SE on calib-dev) is resolvable; note that
"1 SE about .006" assumes the baseline's seed SD .012 and the judge's SE pools both recipes' seeds. The injection
prediction block treats one collapse as "lottery" while `seed_max_error .40` and the ratchet's `G1_stability`
(baseline rate 0 -> 0 allowed) fail the recipe on any seed over .40; partition (b) says the same, so the rule is
consistent, but the prediction text should not suggest one collapse is tolerated.

**Fix.** Commit the four files (after the P1-2 / P1-4 corrections) before the stager runs; add recipe-mean
`score_by_family` for the baseline seeds and each recipe to the judged record (one dict next to `transfer`) so clause
(e) is read from the record; reword the injection prediction.

### P1-7 (note) Things checked and found consistent, with the numbers

- Licence gate: `check_trainable(allow=MANDATE_32M_ALLOW)` passes the file (ANLI 3,500, MNLI 3,500 admitted, MTOP via
  `V2_SOURCES`); the kernel sets `MAYAZ_TIER=mayaz-32m`, so `mandate_allow()` admits them at train time too
  (`run_v2_candidates.py:66-70`). `releasable: false` is in the report and the amendment.
- Item cap: 98,388 < 100,000 (`ITEM_CAPS["mayaz-32m"]`); calib-dev is staged by `stage_data`; the data marker
  `v2_17m_report.json` is written by the same function; `trace.blocks` reads `paws` / `injection` / `applies` by exact
  block name, so paws32 is not traced (fine, r9's PAWS block is). Deadline 4 h: 2 runs per kernel on 2 GPUs at 1.7x
  r9's steps is about 1.5 h plus gating.
- JevBench comparability: the baseline kernels ran before f3fbd87 (c82458e, 2026-10-30 13:29), i.e. at the release's
  512 positions and shipped `max_tokens`; `run_v2gen.py` now pins `MAYAZ_MAX_POSITIONS 512`, `MAYAZ_MEMCAP off`, so
  `inference.py:58-64` serves L = 512, T = shipped - the same render. P1 is the server default; its parity was verified
  bit-identical on 2,293 items (f3fbd87), not on JevBench inputs; a residual difference would show as a non-zero
  `max |dlogit|` and is worth one line in the judged record. proxy_eval renders from `render.json`, so the proxy-dev-32
  baseline sweep and the in-kernel Gen 2 scores use the same render.
- Blocks: intent32 one option-count view per row with V1's bucket mix (2: 3,459; 3-5: 3,535; 6-20: 3,455; 21+: 3,551),
  full label sets (77 / 151 / 60 / 97 distinct golds; MTOP natural prior, GET_WEATHER 9 %, 8 labels with one item);
  yesno32 MNLI 34 groups of two hypotheses, BoolQ 109 passages twice; musique32 states 4-19k chars (mean 10k, about 1.6k
  words) - at 512 training positions the model sees the head of each, which is the design (select-then-read).
- Overlap beyond the scan's three tests: 0 NLI premise matches of MNLI / ANLI / WANLI against any protected NLI item
  (RTE, SciTail, SNLI, WANLI dev); 0 BoolQ question matches outside calib-holdout; 3 ordinal32 prompts match yes/no dev
  HelpSteer2 prompts under normalisation (the builder excludes validation prompts exactly).

## 3. What the re-audit needs

The rebuilt file's report and scan with `v2_calib_holdout` at 0 exact for every block, the ordinal level counts, the
corrected amendment with `family_train_block` set, and `tiers.py` / the judge test diff. No model run is needed.
