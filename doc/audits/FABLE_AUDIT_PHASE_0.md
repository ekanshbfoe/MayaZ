# Fable audit: V2 17M end of Phase 0 (post-phase gate)

Independent, read-only audit, 2026-10-16, of `7c8bc75..02b486d` (38 commits, 49 files) on `v2-research`, against
`doc/V2_17M_ROADMAP.md` rev. 2, `doc/FABLE_SYSTEM_AUDIT_REPORT.md` (R1-R20) and `doc/audits/FABLE_AUDIT_P0_1-3.md`
(P1-P25). "Verified" = read at the cited line or produced by the cited command on this box (`.venv`, CPU, nice'd, no
GPU, no Kaggle). Aggregates only.

## 1. Verdict

**PASS WITH FIXES.** Phase 0 delivered every manifest item, the hash lock matches (`sha256sum -c`: all OK), 155
targeted tests pass, `ruff` is clean, training knobs are off by default, no training/eval/proxy overlap exists
(0 exact state collisions between `train_r2`, the proxy set, Gate 1, calib-dev/holdout, V1 test/eval and JevBench
public), every `train_r2` source is on the licence allowlist, and the Kaggle CPU proxy scores match the local ones
on all 12 shared models (0 item differences).

Four High findings must be fixed **before Gen A is judged** (none blocks Phase 1 Kev labelling): the proxy dev
accuracy is not produced by any kernel or stager, so `pick_recipe` silently promotes on calib-dev (Q1); the proxy's
yes/no families are prior-dominated, so a yes-biased recipe or soup ingredient gains ~8 pt of proxy A for free (Q2);
Gate 0.4's 0.81 is not statistically established (recipe-bootstrap CI [-0.03, 0.92], 0.76 on the real A/B halves)
and is carried by three in-distribution families while the four JevBench-hard families carry no recipe signal (Q3);
and the MuSiQue construction shared by the training block and the proxy family has a lexical shortcut (Q4).

## 2. Findings

| ID | Area | Finding | Evidence | Sev. | Conf. | Proposed fix |
|---|---|---|---|---|---|---|
| Q1 | 0.3/0.4 judge wiring | Nothing computes `proxy_dev` for a run: `kaggle/v2gen/run_v2gen.py` and the stagers never score the proxy set (`grep proxy kaggle/ scripts/kaggle_stage_v2gen.py` = none), but the by-recipe judge reads `g["proxy_dev"]["accuracy"]` and `pick_recipe` falls back to calib-dev when it is None. The Gen B/C gates "proxy-dev above its floor" have no implementation in `ratchet.py` either. | `scripts/v2_judge_generation.py:199,221,250`; `scripts/ratchet.py` (no proxy criterion) | High | High | Add a proxy-scoring step to the gate kernel (A and B separately, per family, `proxy_eval.score`, ~2 min per run on leftover CPU), write `proxy_dev: {A, B, by_family}` into `generation.json`, make `pick_recipe` promote on the **A** mean (B stays the soup's report set), and add a `proxy_dev` criterion to `ratchet.py` (recipe floor as for Gate 1 slices). Refuse to run `--by-recipe` when any run lacks `proxy_dev`. |
| Q2 | 0.4 anti-hedging / prior | The proxy's noul items are 76 % "yes" (A 147/190, B 118/160; adequacy 85 % yes: A 97/15, B 71/17) because HelpSteer2 validation is not balanced the way the training block is (`helpsteer2_block` 50/50). The score used for soup selection, the noul-prior fit's denominator and (once wired) recipe promotion is raw accuracy. A yes-always noul head scores .77 on A noul vs ~.45-.5 for the M1 seeds: about +58 items = **+7.9 pt of proxy A**, seven times the recipe spread (SD 1.1 pt). The per-family check confirms it: adequacy recipe means range .26-.50 (yes-rate differences; M1 under-says yes, `noul_prior_0.9_m1.json`), and that family alone has split-half .96. | `scripts/build_proxy_dev.py:168-181` (no balancing); `scripts/proxy_eval.py:56` (raw mean); `scripts/soup_v2.py:33-35,78-85`; counts from `data/proxy_dev/*.jsonl` | High | High | Rebuild adequacy and fact balanced per label (same salt; pool has 915 adequacy and 1,270 fact rows, enough for 100/100), **or** have `proxy_eval` report per-family balanced accuracy for noul and define the proxy score as the family-balanced mean; use that score in `soup_v2.py`, `pick_recipe` and the Gen B "noul balanced accuracy" gate. Re-run Gate 0.4 on the rebuilt set (Kaggle CPU, scores cached). |
| Q3 | 0.4 statistics | Reproduced split-half 0.8099 (9 recipes, 30 runs). Recipe-level bootstrap of the same statistic: **95 % CI [-0.03, 0.92]**; leave-one-recipe-out ranges 0.72-0.84 (dropping recipe 5 fails the gate); on the fixed A/B halves that soups and the noul prior actually use, r = .62, Spearman-Brown **0.76 < 0.8**. Per family: intent .92, routing .96, adequacy .96 (Q2), ordinal .54, fact .17, extraction -.63, multi_hop_long -.39, nli negative; the recipe means on extraction (.23-.28), multi-hop (.20-.24, below the .25 chance) and NLI (.42-.44) are at chance for every model, so the proxy cannot rank recipes on the JevBench-hard families today. Agreement with JevBench over the 8 V2 recipes alone is rho .12 (the .39 comes from the V1 32M/68M points). `proxy_gate.py` reports no uncertainty for the reliability. | `scripts/proxy_gate.py:32-44,114,132`; `doc/runs/gate_0.4.json`; reproduction script in the scratchpad (recipe bootstrap 300 draws, LOO, fixed halves, per family) | High | High | Report the reliability with a recipe-bootstrap CI and the fixed A/B value; gate on the fixed halves (they are what is selected on); report per-family reliability and recipe spread; state in `gate_0.4.json` that the pass is carried by intent/routing/adequacy. Keep the engineer's PASS as provisional and re-test after Gen A (8 more runs, two recipes with real differences). Do not use proxy differences on extraction/multi-hop/NLI as evidence until a recipe moves them off chance. |
| Q4 | 0.7 data / 0.4 validity | MuSiQue items (train block and proxy family, same generator) pit the gold answer against three **paragraph titles** of non-supporting paragraphs. In `train_r2`: gold is an in-body span in 100 % of items and a title in only 5 %; all three distractors are titles in 98 %. "Pick the option that is not a `Title:` prefix" solves the item without reading; select-then-read makes it easier (the title lines match the option text exactly, so BM25 retrieves them). JevBench multi-hop items have no such cue, so Gen C's "long-state proxy slice improves" gate can pass on the shortcut. | `src/mayaz/data/v2mix.py:229-251`; `scripts/build_proxy_dev.py:217-236`; counts on 1,500 `train_r2` MuSiQue items | High | High | Use distractors of the gold's kind: the intermediate-hop answers from `question_decomposition[*].answer` (in-body entities, the classic multi-hop distractor) plus answers of other questions over the same paragraph set; never raw titles. Rebuild both the block and the proxy family (same salts), re-run the proxy sweep for the 150 items (cached scores for the other 1,350 stay valid). |
| Q5 | 0.8 / roadmap gates | 50 % of the proxy (nli 250, adequacy 200, ordinal 150 of which 94 HelpSteer2, multi_hop 150) is drawn from the three sources that Gen B adds to training (WANLI, HelpSteer2, MuSiQue; validation/test splits of the same datasets). Gen B's "proxy-dev above its floor" then measures in-distribution learning of the new blocks, not transfer. The remaining families are also V1-base sources (MASSIVE, CLINC, BoolQ, Amazon); only SQuAD extraction is unseen in training. | `scripts/build_proxy_dev.py:9-18`; `research/v2-17m/data_report_r2.json` by_block | Medium | High | Report the proxy split into "source in training" vs "source not in training" families; gate Gen B on the latter plus JevBench no-regression (anchor), and treat the in-distribution gain as expected. Add one genuinely unseen long-state family if a licence-clean one exists (e.g. QuALITY is CC BY 4.0, validation split) to give Gen C an out-of-distribution long-state reading. |
| Q6 | 0.5 latency | The claim "memory patterns off at identical latency" is not supported by the two JSONs: medians after the change are slower in 6 of 9 cells (512x20 14.9 -> 17.1 s, 1024x2 11.7 -> 12.6, 1024x20 25.1 -> 27.0, 1024x64 24.5 -> 30.9, 1536x2 24.0 -> 28.0, 1536x64 25.0 -> 29.2 s; +6 to +26 %). The microbench has no thermal control on a box that throttles at 70 C, so this may be throttling, but it is unmeasured. Independently of the fix: a 1,536-token forward takes **23-31 s at 0.1 vCPU** and a 1,024-position K=2 item 12.6 s, which is the Speed axis cost R4 warned about. | `doc/runs/microbench_0.5_m1.json` vs `microbench_0.5_m1_before_fix.json`; `scripts/microbench_onnx.py:41-45` (no `_cool`) | Medium | Medium | Re-run both settings interleaved on Kaggle CPU (or with `_cool` before each cell and 8 runs) and record the paired difference; keep `enable_mem_pattern=False` only if latency is within 5 %. Record the latency table as the Gen C latency budget (JevBench-length items), not only the memory gate. |
| Q7 | 0.5 gate semantics | The gate cell "(1,536, 64)" renders the same sequence as (512, 64) and (1,024, 64): `max_tokens` 1,536 caps K=64 at 182 state tokens / 212 positions in all three (seq_len 1,536). The gate therefore tests "seq_len = 1,536", which is the right bound (seq_len can never exceed `max_tokens`), but not "1,536 positions with 64 options". The bare-ORT process peak (345 MB) excludes FastAPI/uvicorn; the served 17M bench shows +14 MB after load (202 vs 188 MB), so the server peak at that cell is ~360 MB, inside the 400 MB bar. | `doc/runs/microbench_0.5_m1.json` cells; `doc/runs/family_17m_bench_fp32.json` mem_after_load | Medium | High | Label the gate as "seq_len 1,536 (any K)" in the JSON and roadmap; before Gen C ships at 1,024 positions, run `bench_server.py` once on the longest JevBench-like item set so the 400 MB rule is measured on the server process. |
| Q8 | 0.4 contamination scan | The commit message says exact + MinHash removal against "all training data, calib, Gate 1, V1 eval/test and JevBench"; the code runs MinHash only against calib files and JevBench (`near` is filled only when `"calib" in f.name`), exact keys against the rest. My own exact check finds 0 overlaps everywhere and HelpSteer2 prompts / WANLI premises are disjoint, so no leak is observed; but 8 states appear in both halves under two families (5 intent/routing from the same MASSIVE utterance, 3 adequacy/ordinal from the same HelpSteer2 pair, whose labels determine each other) and 1 state is duplicated inside B. | `scripts/build_proxy_dev.py:239-256,279-296` (per-family `seen`, protected `keys` never extended with kept items) | Medium | High | Deduplicate by normalised state across families before the half split (keep the first family), and run the MinHash scan against `train_r2`, Gate 1 and V1 eval as the message claims (the signature matrix is ~60k x 64, seconds). Record the near-dup counts per protected set in the manifest. |
| Q9 | 0.3 soup-vs-soup | Still absent (P9): no soup path in `ratchet.py` or the judge; `soup_v2.py` reports proxy B only. Phase 6 step 4 and the "finalists judged soup vs soup" rule have no tool. Also, once Q1 is wired, if recipe promotion uses the A+B mean, B is consumed by recipe selection and is no longer a clean report set for the soup. | `scripts/ratchet.py`; `scripts/soup_v2.py:86-96`; roadmap "Judging" | Medium | High | Promote recipes on A only (Q1); add `--soup` mode to the judge that runs Gate 1 + JevBench on `soup.pt`'s export and ratchets it against the baseline recipe's soup (built from `best.json` seeds' archived `ckpt.pt`). Schedule before Gen A's finalists, not Phase 6. |
| Q10 | 0.1 backbone pin (R17) | `BACKBONE_REVISION` is defined in `scripts/kaggle_stage_v2train.py:20` but not placed in `JOB`; `kaggle/v2train/run_v2train.py:52` calls `snapshot_download` without `revision=`. Only the fused `v2gen` path is pinned. | `scripts/kaggle_stage_v2train.py:53`; `kaggle/v2train/run_v2train.py:52`; `kaggle/v2gen/run_v2gen.py:92` (pinned) | Medium | High | Two-line fix: add `"backbone_revision"` to the v2train JOB and pass it to `snapshot_download`; or delete the legacy kernel path so it cannot be re-run unpinned. |
| Q11 | roadmap fidelity | `doc/V2_17M_ROADMAP.md` still states Gate 0.4 as "Spearman rho >= 0.6 against their JevBench readings"; the replacement (split-half >= 0.8, agreement reported) exists only in docstrings and `gate_0.4.json`. 0.7/0.8 still list SQuAD-origin DocNLI (omitted, engineer-approved) and the 0.8 table (PAWS 2,500, injection 2,200, noise 1,000) differs slightly from `train_r2` (2,359 / 2,180 / 984; base 35,177 >= 35k; total exactly 50,000). CondaQA is absent from `train_r2` without a recorded decision. | roadmap lines 45-56, 63-80; `data_report_r2.json` | Low | High | Amend the roadmap in place with dated decision notes (Gate 0.4 replacement, DocNLI out, CondaQA out, realised counts). |
| Q12 | 0.4 integrity | `data/proxy_dev/*.jsonl` are untracked (`git ls-files` empty) and not hash-locked; the manifest holds their sha256 but no test verifies the files against it (`tests/test_immutable.py` skips missing `data/` entries). `build_proxy_dev.py` has no tests. The Kaggle copy is whatever was on disk at staging time. | `research/IMMUTABLE.sha256`; `tests/test_immutable.py:22-27`; `research/v2-17m/proxy_dev_manifest.json` | Low | High | Add the two proxy files to `IMMUTABLE.sha256` (engineer approval) and a test that checks them against the manifest when present; add unit tests for `_choice_subset`, the half split and the overlap filter. |
| Q13 | 0.6 select-then-read | JSON/dict states (`state_text` = single-line `json.dumps` with `": "`) split at every `: ` into ~5-token units (187 units for a 3.5k-char dict); each selected unit reserves a gap token, so a selected JSON state becomes a sequence of key/value fragments interleaved with `[unused2]`. Not a memory or determinism problem (render cost measured 6 ms vs 3.7 ms without select on a 5k-char state; cache stays bounded), but the selection quality on API-style states is untested. Within-budget states are byte-identical (test exists). | `src/mayaz/model/render.py:122,131-144`; measurement on this box | Low | High | Do not split on `:` when the state is a dict/list (or merge units shorter than ~16 tokens with their neighbour); add a JSON-state selection test. |
| Q14 | 0.9 barrier gate power | 735 items: one item = 0.14 pt, but the SE of a difference between two correlated readings on 735 items is about 1.2 pt, so "barrier < 1 pt at alpha 0.5" cannot be distinguished from noise. The measured curve (.494, .494, .501, .499, .494) is consistent with zero barrier, and the unaligned-head result is a stronger test than the aligned one planned. | `doc/runs/barrier_0.9_m1.json`; `scripts/soup_v2.py:63-72` | Low | High | Evaluate the barrier on A + B (1,500 items, report only the curve, no selection) or on the full calib-dev loss (continuous, lower variance) and state the SE next to the gate. Keep the aligned-head re-measurement in Gen A. |
| Q15 | 0.9 noul prior stats | `paired_gain` bootstraps over the pooled (release x item) vector as if independent; the same item across 5 seeds is correlated, so the CI is too narrow. Moot (rejected on balanced accuracy, the pre-registered objective), but the tool would mislead a future accept. | `scripts/noul_prior.py:44-49,101` | Low | High | Resample items, not rows (bootstrap over `n_B` item indices and average across releases). |
| Q16 | 0.1 archive integrity | `valid_weight` returns False whenever `onnx` is not importable, so on a box without `onnx` every archived ONNX is listed in `WEIGHTS_PENDING` forever (prior audit §5.7, still open). | `scripts/v2_judge_generation.py` `valid_weight` (commit 6b15711) | Low | High | Fall back to a header check (`onnxruntime` can load it) or raise when `onnx` is missing. |
| Q17 | prior P-items | Still open from P0.1-0.3: P12 (periodic checkpoints evaluate raw weights, the final one EMA), P13 (per-step yes-share SD not logged), P15 (a spec with `recipe` on some candidates falls to the legacy path silently: `by_recipe = all(...)`), P17 (preflight test list unchanged), P24 (`band_gate`/`schedule` unvalidated), P25 (`bench` copied from the previous best on promotion). | `src/mayaz/train/loop.py:179-193,227-236`; `scripts/kaggle_stage_v2gen.py:74`; `scripts/v2_judge_generation.py:276` | Low | High | As proposed in the P0.1-0.3 audit; P24 and P25 are five-minute fixes and should land before Gen A (Gen A's EMA arm must set `band_gate: "gold"` explicitly and a typo trains the old behaviour). |
| Q18 | licences | Every `train_r2` source is in `ALLOWED_LICENCES` (17 sources checked against the registry; `check_trainable` runs in the builder and in `run_v2_candidates.py`). One registry entry predates Phase 0 and is worth a source-level check like the one done for MuSiQue: `SetFit/amazon_reviews_multi_en` is a mirror listed apache-2.0; the original Amazon Reviews Multi corpus was withdrawn by Amazon and its own terms were not permissive. 2,960 base items and the proxy ordinal family use it. | `src/mayaz/data/sources.py:108-109`; `data_report_r2.json` sources | Low | Medium | Verify the mirror's licence provenance and record it in the `V2_SOURCES` comment; if unverifiable, swap the score bucket's source (HelpSteer2 helpfulness ordinals already exist) before the public V2 release. |

Verified as claimed (no finding): tokenizer cache bound (2,000-char / 2M-char rule, `render.py:70-98`); `head_seed`
split with legacy init when absent (`run_v2_candidates.py:47-57`, tests); EMA decay `1 - 1/(frac x steps)` with
warm-up correction and `ema_frac=0` = off; LLRD formula and `llrd=1` = previous optimiser; `band_gate="gold"`
semantics (R9); `balance_yes` off by default; `recipe_bootstrap` with one run per side = `paired_bootstrap`;
MAD small-sample table and `sqrt(1/S_a + 1/S_b)`; `judge_stability` count rule (P3); `ANCHOR_MIN_LO -0.03` for recipe
means and `best.json` anchor = M1's 5 runs (0.4182, P6); legacy judge promotes on calib-dev only (P8); recipe-name
collisions raise in judge and stager (P2); dropped runs recorded (P11); licence gate at both load points (P10);
`enable_mem_pattern=False` + arena off, one thread, no torch in `server/requirements.txt`; K > 64 renders at <= 512
positions with `select=False` (`inference.py:40-46`, test); `soup_v2.py` refuses mixed `head_seed`, ranks/accepts on
A, reads B once, never opens calib or JevBench; `noul_prior.py` fits on A with balanced accuracy and the rejection is
correct (B balanced accuracy .544 -> .515); `train_r2` sha256 matches its report; base 35,177 >= 35,000 with
`--min-base`; HelpSteer2 held-out prompts excluded (0 shared); selector fire rate reported (MuSiQue 1.0,
HelpSteer2 .42); Kaggle CPU proxy scores identical to local on 12 models.

## 3. Status of prior items in Phase 0 scope

| Item | Status | Where |
|---|---|---|
| R1 fire rate / long-state data | Closed | `build_v2_17m.py:_fire_rate`, MuSiQue 3,000 (but see Q4) |
| R2 tokenizer cache | Closed | `render.py:70-98` |
| R3 memory at L=1,536 | Closed (gate 345 MB < 360) | `microbench_0.5_m1.json`; masks unchanged, `max_tokens` held at 1,536 |
| R4 latency at 512/1,024/1,536 | Measured, not gated | Q6: 12-31 s per forward at 0.1 vCPU |
| R5 soup selection leak | Closed | `soup_v2.py` (A select / B report) |
| R6 head_seed split | Closed | `run_v2_candidates.py:build_model` |
| R7 soup-vs-soup judging | **Open** | Q9 |
| R9 band gate on gold | Closed (opt-in) | `aux.py:51-61` |
| R12 base >= 35k | Closed | `--min-base`, 35,177 |
| R13 ANLI / DocNLI | Closed | `sources.py:33-34`; DocNLI omitted |
| R14 licence gate in code | Closed | `check_trainable` x2 |
| R15 failure rate + MAD floors | Closed | `gate1.py:223-257`, `ratchet.py:98-113` |
| R16 best-ever anchor | Closed | `judge_anchor`, `best.json.anchor_jev` |
| R17 backbone pin | **Partial** | Q10 (v2train path unpinned) |
| R18 EMA step-scaled | Closed | `loop.py:49-72` |
| R20 noul prior <= +3 items | Closed (rejected, 0 items) | `noul_prior_0.9_m1.json` |
| R8, R10, R11, R19 | Phase 1 / not Phase 0 | - |
| P1 rss from JevBench VmHWM | Closed | `resolve_rss` |
| P2 recipe collisions | Closed | `group_recipes`, stager |
| P3 stability at unequal seeds | Closed | `judge_stability` |
| P6 anchor rule + seed | Closed | `ANCHOR_MIN_LO`, `best.json` |
| P7 MAD small-sample | Closed | `mad_small_sample` |
| P8 legacy JevBench promotion | Closed (by-recipe still opt-in) | `v2_judge_generation.py:352-354` |
| P9 soup-vs-soup | **Open** | Q9 |
| P10 licence gate at load | Closed | `run_v2_candidates.py:73` |
| P11 dropped runs / targets reuse | Closed | `judge_recipes` |
| P14 cache clear test | Partial | `test_render.py:167` asserts the bound, clear path still untested |
| P16 soup head_seed assert | Closed | `soup_v2.py:74-77` |
| P12, P13, P15, P17, P24, P25 | **Open** | Q17 |
| P23 promotion on calib-dev until 0.4 lands | **Still in effect** | Q1 (proxy not wired) |

## 4. Phase 1 readiness (Kev-4B on the judgement pool + HelpSteer2 only)

- **Before any judged generation** (Gen A), land Q1 (proxy in the kernel + judge, promotion on A), Q2 (balanced
  noul score), P24/P25, and decide Q4 (MuSiQue distractors) so Gen B/C data are built once. Phase 1 labelling itself
  does not depend on them.
- **Scope guard.** `train_r2` carries `meta.label_source` (gold_v2 11,659; teacher 26,139; teacher_gold_mix 7,747;
  gold_soft 4,455). Add a builder assertion that items in blocks `paws`, `applies`, `injection`, `ood`, `noise`,
  `musique` keep a gold label source, so a Kev relabel file can never touch the human-gold blocks (roadmap "Data"
  rule). The licence gate already covers any relabelled file at load time.
- **PAWS agreement gate >= 0.9.** PAWS-Wiki dev is the Gate 1 PAWS source: measuring Kev on it is read-only and
  fine, but the agreement script must not write those rows anywhere under `data/mayaz_v2_17m`. For BoolQ, measure on
  the V1 eval subset (`data/mayaz_v1/eval/boolq.jsonl`), not on the validation rows that now form the proxy fact
  family, so the proxy stays untouched by teacher-development work.
- **Targets.** Kev at tau = 1, both option orders for noul (drop flips), gold anchor with margin >= 0.3 via
  `distil_items`; Gen B's Kev arm must set `band_gate: "gold"` explicitly (default is still `target`, R9).
  HelpSteer2 adequacy rows have a gold label, so the gold anchor exists for the whole judgement pool; WANLI too.
- **Disclosure.** R11 (Kev data card vs JevBench exposure) is still open; add the statement to the data report.
- **Budget.** Kev on 3,800 items x 2 orders at today's lengths is well inside 3 GPU-h; HelpSteer2 states (median
  2,076 chars, max 8,195 in the proxy; 42 % exceed 512 positions) are the long tail. The proxy sweep found no GPU
  quota on the main account; Phase 1 is planned on the alternate one.
- **Expectation management.** With Q3's per-family numbers, Gen B's proxy gain will come from adequacy/NLI
  (in-distribution); the JevBench anchor (`G2_anchor`, -3 pt on recipe means) is the only transfer check until a
  recipe moves extraction/multi-hop off chance.

## 5. Counts

Critical 0, High 4 (Q1-Q4), Medium 6 (Q5-Q10), Low 8 (Q11-Q18).
