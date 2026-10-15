# Fable audit: V2 17M Phase 0.1-0.3 code (post-phase gate)

Independent, read-only audit, 2026-10-15, of the change set `2b87032..dc6dac4` (13 commits, 24 files) on
`v2-research`, against `doc/V2_17M_ROADMAP.md` rev. 2, `doc/FABLE_SYSTEM_AUDIT_REPORT.md` and `doc/rules/v2.md`.
"Verified" = read at the cited line or produced by the cited command on this box (`.venv`, CPU, nice'd, no GPU,
no Kaggle, no many-seed `ratchet.py` run). Aggregates only.

## 1. Verdict

**PASS WITH FIXES** for proceeding to Phase 0.4 (the proxy dev set is CPU work that does not touch the judge).
**Three findings block any `--by-recipe` judging (Gen A onward)**: P1 (no recipe can ever be promoted), P2 (runs
silently dropped on recipe-name collisions) and P3 (the stability criterion fails a 5-vs-4-seed comparison that has
the same number of collapsed seeds on both sides; reproduced on the real M1 vs g9-lr15 injection errors). P1-P2 are
judge-side (not hash-locked); P3, P6 and P7 touch `scripts/ratchet.py` / `src/mayaz/eval/gate1.py` and need an
engineer decision plus a hash-lock update.

What I confirmed as claimed: hash lock matches both locked files (`sha256sum -c`: all OK); all 102 new/affected tests
pass locally (69 evaluator/judge/sources/render + 33 train); `head_seed` is wired in every path including the
kernel smoke run (`cands[:1]` carries the same dict); the legacy init is bit-identical without `head_seed`;
`balance_order` handles single-label templates and mixed units without error; the licence gate passes all 50k-item
training files present (`train.jsonl`, `train_h3`, `train_k2`, `train_kd`) and the OOD/applies/noise/injection
blocks only re-use permissive V1 sources (`UNRELATED_SOURCES` = dbpedia14/boolq/snli); the backbone pin reaches
`snapshot_download(revision=)` in the fused kernel; no HTML placeholder weights exist among the 53 archived
failures; a 5+4-seed `recipe_bootstrap` costs ~2.5 min (3.0 s at n=10, x50) and ~0.4 s for the floors, well inside
the kernel's 1,800 s timeout, and it runs after training when all CPUs are free.

## 2. Findings

| ID | Sev. | Evidence (file:line) | Failure scenario | Fix | Effort |
|---|---|---|---|---|---|
| P1 | **Critical** | `scripts/ratchet.py:181-185` sets `rss` and `latency` to PENDING whenever no bench is given; `scripts/v2_judge_generation.py:200-206` builds the by-recipe ratchet command with no `--a-bench/--b-bench` and ignores `--bench-dir`; `effective()` `:93-98` returns PASS only when every criterion except `latency` is PASS; `pick_recipe` is fed `verdict == "PASS"` only (`:231-232`). Verified: `effective()` on a criteria set with `rss: PENDING` returns `PENDING`. | Under `--by-recipe`, every recipe's verdict is at best PENDING, so **no recipe can ever be promoted**; `best.json` never advances, the anchor never moves, Gen A..D cannot ratchet. The dry run on g7 would have shown PENDING, not PASS, and did not catch it because all g7 recipes FAIL anyway. | In `judge_recipes`, derive `rss` from the JevBench runs already measured: `vmhwm_max_mb_run` of `G2_jevbench` (`ratchet.py:84-89`), PASS when `< 400` and not NaN (guard NaN: Python `max` with NaN is order-dependent, `ratchet.py:117-121`); keep `latency` PENDING-allowed and bench the promoted recipe's soup at ship time (roadmap Phase 6 step 6). Alternatively plumb `--bench-dir` per run. Add an end-to-end test of `judge_recipes` on a fake generation that expects a promotion. | 1-2 h |
| P2 | **High** | `scripts/v2_judge_generation.py:150-157` `group_recipes` groups by `recipe_key` then re-keys by `cand["recipe"]` in a dict comprehension; `kaggle/v2gen/run_v2gen.py:197-200` groups by `c["recipe"]` only. Verified: 4 runs named "A" with two lr values -> `{"A": ["a-s2", "a-s3"]}` (2 runs silently lost); identical configs named "A" and "B" -> merged under "A". | A typo in one seed's `train` block (or an intentional two-config recipe name) drops the other runs from judging, promotion and archiving without any message, and `new_seeds` (`:234-236`) then omits them from the next baseline. Kernel and judge groups differ, so the kernel ratchet is never reused (`candidate_runs` mismatch) and the local recompute judges a different set. | Key groups by `(name, recipe_key)` and raise when one name maps to two keys or one key to two names; have the stager assert the same (`kaggle_stage_v2gen.py:74`). Test both collisions. | 1 h |
| P3 | **High** | `scripts/ratchet.py:96-107` `judge_stability`: `ok &= rb <= ra` on `failure_rate` shares (`gate1.py:245-247`). Verified on real data: M1 5 seeds injection errors [.105, .192, .553, .112, .117] (1 collapse) vs g9-lr15 4 seeds [.027, .138, .223, .807] (1 collapse) -> `rate_a = 0.20`, `rate_b = 0.25` -> FAIL. | The approved Gen A design is exactly 5 M1 seeds vs 4 candidate seeds. One collapsed seed on each side (M1 already has one on injection) fails the candidate for "more collapses" although the count is equal; the criterion's granularity (1/4 vs 1/5) decides, not stability. Conversely with S_b = 2 one collapse reads 0.50 and with S_b = 8 it reads 0.125, so the rule is sensitive to seed count, not to the recipe. | Compare counts with the resolution of the smaller side: FAIL only if `rb > ra + (1/S_b)/2` (i.e. strictly more collapses after rounding to the candidate's grid), or use a one-sided Fisher exact test at alpha = 0.2 on the 2x2 collapse table; document the rule next to `FAIL_AT`. Hash-locked: engineer approval + `IMMUTABLE.sha256`. Test the 1/5 vs 1/4 case. | 1 h + approval |
| P6 | Medium | `scripts/ratchet.py:110-114` `judge_anchor` reuses `JEV_MIN_LO = -0.065`; `v2_judge_generation.py:237-239` moves the anchor only on a higher mean; `research/v2-17m/best.json` has no `anchor_jev`, so the first by-recipe generation runs without the drift guard (G2_anchor absent, `:204-205`). | R16 asked for "no regression vs the best-ever mean"; a lower bound of -6.5 pt vs the best-ever allows the whole -6.5 pt drift the audit flagged, in one step instead of five. A recipe promoted on proxy-dev can sit 5 pt under the best-ever JevBench mean and still pass both G2 criteria. | Tighten the anchor rule by engineer decision (e.g. paired delta of means >= -2 pt, or lower bound > -3.25 pt = half the G2 width) and seed `best.json` with `anchor_jev` = the M1 seeds' JevBench runs and `anchor_jev_acc` = their mean before Gen A. Hash-locked change. | 30 min + approval |
| P7 | Medium | `src/mayaz/eval/gate1.py:222-231` `robust_scale` = 1.4826 x MAD pooled by (S-1); `:234-242` `recipe_floor` = scale x sqrt(1/S_a + 1/S_b); `ratchet.py:165` floors at 0.01. Monte Carlo (normal, 4,000 draws): E[1.4826 MAD]/sigma = 0.84 (S=2), 0.68 (S=3), 0.73 (S=4), 0.82 (S=5), pooled 5+4 = 0.79. | Floors are 20-30 % too tight at the planned seed counts, on top of the intended tightening from sqrt(1+1/S) to sqrt(1/S_a+1/S_b) (1.10 -> 0.67): a difference of recipe means of ~0.55 sigma(one seed) is treated as beyond noise. On discrete slices (order; wide_k cell means with few groups) MAD is 0 whenever half the seeds tie, collapsing the floor to the 0.01 minimum. Real example: injection floor 0.0485 while the seed spread of the same recipes spans 0.03-0.81. | Multiply by the finite-sample consistency factor (1/0.82 at S=5, 1/0.73 at S=4, 1/0.68 at S=3; a small table keyed by S), or use the median of the pooled absolute pairwise differences (Sn/Qn); keep the 0.01 minimum. Document the bias in the docstring. Hash-locked change. | 1 h + approval |
| P8 | Medium | `scripts/v2_judge_generation.py:318-319` (legacy path) still promotes by `max(jevbench, calib_dev_acc)`; `:294-298` uses the sd-based floor; `--by-recipe` is an opt-in flag (`:265`). | Running the judge without `--by-recipe` after `best.json` carries seeds silently selects on JevBench, the one thing rev. 2 forbids, and writes a `best.json` in the old schema (no `recipe`, no `anchor_jev`). | Make by-recipe the default when `best["seeds"]` has >= 2 runs, and refuse JevBench-ordered promotion in the legacy path (error, not warning). | 30 min |
| P9 | Medium (deviation) | Roadmap 0.3 lists "Soup-vs-soup comparison"; the diff adds no soup path to `ratchet.py` or the judge (only a note at `v2_judge_generation.py:244`); `scripts/soup.py:1-6` still ranks and accepts ingredients on calib-dev (R5), unchanged in this range. | Phase 0.3 is reported complete while one of its five items is missing; if left to Phase 6 the soup is again selected on the bar/temperature set. | Record 0.3 as 4/5 delivered; schedule soup-vs-soup + proxy-A selection (R5) as a Phase 0.4 follow-up once proxy dev exists, before Gen A's barrier test. | 0.5 day (later) |
| P10 | Medium | `src/mayaz/data/sources.py:256-271` `check_trainable` is called only from `scripts/build_v2_17m.py:138-141`; `scripts/build_distil.py:63` writes a `train.jsonl` without it; `scripts/run_v2_candidates.py:68-71` loads any `train_file` with only a cap check. | Phase 1 Kev labelling and any KD/relabel writer produce training files that bypass R14; a `docnli` (whole) or `anli` row in a relabelled file trains unnoticed. | Call `check_trainable` in `run_v2_candidates.py` after `load_items` (cheap: 50k dict lookups) so every trained file is gated regardless of writer; keep the builder call. | 15 min |
| P11 | Medium | Reuse: `v2_judge_generation.py:196-209` checks `against`, `candidate_runs`, JevBench rule but not `targets` (the legacy path does, `:43`) nor the baseline seed ids; kernel writes `"id": name` (`run_v2gen.py:211`) not `gen-name`. Crash: kernel groups any run with Gate 1 preds (`:198-200`) even when its JevBench run failed (`gate()` `:130-132` sets `rc` but preds already exist), so `ratchet.py` dies on a missing `results.jsonl`, writes no JSON, and the judge's `json.loads(out.read_text())` (`:207`) raises `FileNotFoundError` and aborts the whole generation. | One failed JevBench run (timeout, OOM) takes down the judging of every recipe; a target edit between staging and judging is served from the stale kernel JSON. | In `judge_recipes`, exclude runs without `jevbench/<cid>/mayaz-17m-C/results.jsonl` (mark the recipe NOT_JUDGED if < 2 remain), wrap the subprocess + read in a try that records a FAIL-with-reason, and add `targets` and the sorted baseline ids to the reuse check (write them into the kernel JSON). Same filter in the kernel. | 1 h |
| P12 | Low | `src/mayaz/train/loop.py:49-72, 218-219, 227-236`: (a) periodic checkpoints (`:227-228`) evaluate raw weights, the final one EMA weights, so `history` mixes the two; (b) `on_step` early stop (`:225-226`) keeps the planned `total`, so the decay horizon is sized to the planned run; (c) a GradScaler-skipped step still calls `update` (harmless: averages unchanged weights) and advances the warm-up schedule; (d) shadow lives on the GPU in fp32 (17M x 4 B = 68 MB, fine on T4; model params are fp32 under autocast so `.float()` is a no-op). | Only (a) matters if `eval_every_samples` is ever lowered for checkpoint selection: raw-vs-EMA readings would be compared. | Evaluate periodic checkpoints on a temporary `copy_to` of the EMA (swap, evaluate, restore) or log `"ema": False` in the record; recompute `decay` on early stop is unnecessary. | 30 min |
| P13 | Low | `src/mayaz/train/data.py:68-84` interleaves each template's yes/no items over the epoch order; at realistic sparsity (PAWS 3,177 of 44k, 4.6 items per 64-item step) the per-step yes-share SD is 0.147 and 36/688 steps hold <= 1 PAWS item (verified by simulation). | The knob is epoch-level interleaving, not in-batch balance; its effect on F12 at this sparsity is likely small, and the name promises more than it does. | Keep it (harmless, off by default), rename the docstring claim, and report the per-step share SD in `metrics.json` so Gen A can tell whether it did anything. | 15 min |
| P14 | Low | `tests/model/test_render.py:162-167`: 50 x 1,990 chars = 100k chars, never reaching `CACHE_MAX_TOTAL_CHARS` (2M), so the clear-all branch (`render.py:88-90`) is untested; `_cache_chars` is not reset by `_cache.clear()` calls from tests. | A regression in the clear path (e.g. forgetting to reset `_cache_chars`) would pass CI. | Monkeypatch `render.CACHE_MAX_TOTAL_CHARS` to 5,000 in the test and assert the cache was cleared and still correct. | 10 min |
| P15 | Low | `research/v2-17m/generations/g9.json` carries the recipe under `arm.recipe`; the new code reads top-level `cand["recipe"]` (`kaggle_stage_v2gen.py:74`, `run_v2gen.py:200`, judge `:157`). | Re-staging a g9-style spec silently runs the legacy single-run path; a mixed spec (some cands with `recipe`) also falls back to legacy. | Stager: require `recipe` on all cands when any has it (error otherwise); note the field in `run_v2_candidates.py`'s usage docstring. | 10 min |
| P16 | Low | `scripts/run_v2_candidates.py:46-56` head_seed split is correct (deterministic head given `head_seed`, encoder init draws are overwritten by `load_state_dict`); `recipe_key` (`v2_judge_generation.py:80-83`) ignores `head_seed`. | Runs of one recipe with different `head_seed`s are judged together (fine) but cannot be souped; nothing checks the shared-head precondition before Phase 6. | Assert a single `head_seed` across ingredients in the soup script; include `head_seed` in the `train_summary` top-level keys (it is already inside `cand`). | 15 min |
| P17 | Low | `kaggle/v2gen/run_v2gen.py:83-86`: the non-GPU preflight runs `test_render/test_loss/test_data/test_aux` only; `tests/train/test_loop.py` (EMA, LLRD, balance) and `tests/train/test_v2_candidates.py` (head_seed) run only locally; the 30-step smoke uses `cands[0]` only. | A Kaggle torch version that breaks `EMA.copy_to` dtype handling or `_encoder_lr` parsing surfaces only in the trained candidates. | Add the two test files to the preflight list (seconds) and order Gen A so `cands[0]` is the recipe with all knobs on. | 5 min |
| P23 | Low (deviation, interim) | `pick_recipe` falls back to calib-dev mean (`:174`) and `calib_dev_recipe` is the bar on the same set; temperatures are fitted on calib-dev (`run_v2_candidates.py:101-105`). | Until proxy dev exists (0.4), promotions select on the bar/temperature set (R5). | Accepted by the roadmap as interim; do not run a judged generation before 0.4 lands. | 0 |
| P24 | Low | `loop.py:39` `band_gate` and `:30` `schedule` are free strings; `band_penalty` treats anything but `"gold"` as the target gate. | A typo (`"Gold"`) silently trains the old behaviour. | Validate in `TrainConfig.__post_init__`. | 5 min |
| P25 | Low | New `best.json` copies `bench` from the previous best (`v2_judge_generation.py:243`); the legacy `judge_bench` would then compare a future candidate's latency against a different model's bench. | A stale latency bar once P1's rss fix lands and someone passes `--bench-dir`. | Set `bench: null` on recipe promotion and require a fresh bench of the shipped soup. | 5 min |

Statistics sanity I checked and found correct: `recipe_bootstrap` with one run per side equals `paired_bootstrap`
(test + code path), delta = mean B - mean A, NaN-slice handling; `sqrt(1/S_a + 1/S_b)` is the right factor for a
difference of means given a per-seed scale; `judge_jev` handles single and multi-run sides (`max(*[...])` always has
>= 2 arguments); `FAIL_AT = 0.40` sits between the learned (PAWS .18-.26, applies .11-.12, injection .03-.22) and
collapsed (.44-.81) error clusters of the real seeds.

## 3. Resource and memory

- Tokenizer cache: 2M chars of keys + ~500k token ids as Python ints ~ 20-25 MB RSS at most; texts > 2,000 chars
  are never cached, so the tournament path re-tokenises a long state per chunk pass (5-10 ms each, negligible). R2
  closed.
- EMA shadow: 68 MB fp32 on the GPU, released with the model; nothing reaches the 512 MB server (export uses the
  averaged weights, same ONNX size).
- In-kernel recipe ratchet: ~2.5 min and < 300 MB per recipe at 5+4 seeds, after training, inside the 1,800 s
  timeout; a timeout leaves no JSON and the judge recomputes locally (2.5 min per recipe on this box). The 4 h
  watchdog does not cover the ratchets (they run after the loop); with two recipes that is ~5 min, fine.
- Archiving a failed recipe copies 4-5 x ~70 MB checkpoints; disk only.

## 4. Deviations from rev. 2 / rules

- Licences: ANLI eval-only, whole DocNLI eval-only, DocNLI SQuAD-origin registered, ContractNLI eval-only; gate in
  code (R14) at the builder, but not at every writer (P10).
- Anti-hedging: band gate on gold (R9) is implemented and tested; the default stays `target`, so Gen A's "+ gold-gated
  band penalty" arm must set `band_gate: "gold"` explicitly. Human-gold blocks are untouched by this range (the Kev
  path does not exist yet).
- Seed souping: `head_seed`/`seed` split delivered and wired everywhere; soup-vs-soup judging not delivered (P9);
  the barrier test (0.9) is still to come.
- JevBench never selects in the by-recipe path (verified `pick_recipe` test), but the legacy path still does (P8),
  and the anchor is looser than R16 asked (P6).
- Backbone pin: fused kernel only; `kaggle/v2train/run_v2train.py:52` and `kaggle/train/run_train.py:77` remain
  unpinned (legacy kernels; add the revision if either is ever re-run).

## 5. Test adequacy (important behaviours without tests)

1. `judge_recipes` end to end on a fake generation (promotion, `best.json` schema, PENDING rss) - would have caught P1.
2. `group_recipes` name/config collisions (P2) and the kernel/judge grouping equivalence.
3. `judge_stability` with unequal seed counts (P3).
4. Tokenizer cache clear-all path (P14).
5. `balance_order` on a template with a single label and on mixed-label units (verified manually, untested).
6. EMA under `max_steps`/`on_step` early stop and with `eval_every_samples` < run length (P12a).
7. `valid_weight` on a truncated zip; `onnx` import absent (it returns False silently, so the ONNX is listed in
   `WEIGHTS_PENDING` forever on a box without `onnx`).
8. The kernel's `recipe_ratchets` has no local dry run; it can be exercised with `V2_WORK`/`V2_INPUT`, `backbone:
   "tiny"` and `device: "cpu"` on this box in minutes.

## 6. Counts

Critical 1 (P1), High 2 (P2, P3), Medium 6 (P6, P7, P8, P9, P10, P11), Low 9 (P12-P17, P23-P25).
