# Fable audit: V2 17M after Phase 1 / 1b (post-phase gate)

Independent, read-only audit, 2026-10-18, of `601d29b^..HEAD` (22 commits, 41 files: the Kev-4B attempt, the Phase 1b
dual teacher, the Gen B data build) on `v2-research`, against `doc/V2_17M_ROADMAP.md` (Phase 1, 1b, Gen B), the
approved plan rev. 3 (`role-goal-you-staged-bentley.md`), `doc/audits/FABLE_AUDIT_PHASE_0.md` (Q1-Q18) and
`doc/FABLE_SYSTEM_AUDIT_REPORT.md` (R1-R20). "Verified" = read at the cited line or produced by the cited command on
this box (`.venv`, CPU, nice'd, no GPU, no Kaggle, no downloads; raw run files under `runs/phase1b/full` and
`data/interim/dualteacher` read locally). Aggregates only; no item text, per-item prediction or address appears here.

Engineer decisions taken as given: Kev-4B halted (PAWS agreement 0.82 < 0.90); PAWS teacher-eval only, MNLI
teacher-training only, base relabel = BoolQ only; the out-of-fold balanced-accuracy bar lowered from Kev + 0.10
(0.745) to Kev + 0.05 (0.695) on 2026-10-18 after the full run; `fit_bias_temp` fixed after the full run (f656e21).

## 1. Verdict

**PASS WITH FIXES.** The Phase 1b pipeline is sound where it matters most: every out-of-fold DeBERTa logit comes from
a model that never saw the item or its group (0 of 6,511 OOF ids in their fold's training ids, 0 group overlaps, the
30k pool identical across folds and decontaminated at segment level, HelpSteer2 never in any DeBERTa training set);
Qwen's (T, b) and the BoolQ ensemble weight are cross-fitted; the two agreement suites share no segment with any
teacher-training item; the exclusion keys cover every fold item and every calib/holdout/test set (V1 and V2);
`doc/runs/phase1b_teachers.json` and `teacher_probs.jsonl` reproduce byte-for-byte from the raw files, and my own
implementations of balanced accuracy, yes-rate, ECE and the logistic (T, b) fit agree to 4 decimals; all 5,952 KD
targets equal `kd_target(onehot, log p, alpha .5, margin .3)` exactly, sum to 1, keep gold on top by >= 0.3, and the two
Gen B arms are byte-identical outside `target`/`meta`, with the gold arm changing only base BoolQ (2,152) and its 65
BoolQ noise views. The hash lock holds (24/24 OK), locked evaluators are untouched in scope, `pytest -q` 435 passed,
`ruff` clean, MNLI appears in no mix (0 rows), teacher licences are pinned by revision, no commit in scope carries a
trailer.

Two High findings must be fixed **before Gen B is dispatched**: the Gen B comparison is confounded with label-smoothing
strength, in opposite directions per block (KD gold mass .912 on BoolQ, .812 on HelpSteer2, .837 on WANLI, against a
flat .900 in the gold arm), and 41 % of HelpSteer2 KD targets sit in the band-penalty dead zone, so the design needs a
permuted-teacher control arm and `band_gate: "gold"` in both arms (S1); and the Gen B gate "noul balanced accuracy
improves" has no implementation or pre-registered measurement set (S2). The post hoc bar (S3) is recorded as a
Medium: both relabel teachers pass 0.695 by only 1.8-2.1 SE and miss the pre-registered 0.745 by 2.6-3.2 SE, and 27-28 %
of their WANLI / HelpSteer2 labels disagree with gold; the gold anchor bounds the damage (gold mass >= .65 on every
binary item), so the risk for Gen B is bounded softening toward wrong answers on ~1,050 items, not wrong labels.

## 2. Findings

| ID | Area | Finding | Evidence | Sev. | Conf. | Proposed fix |
|---|---|---|---|---|---|---|
| S1 | Gen B design | The two arms differ in smoothing strength, not only in teacher knowledge, and in **opposite directions per block**: KD gold mass BoolQ .912 (gold arm .900), HelpSteer2 .812, WANLI .837; TV distance KD vs gold .083 / .105 / .125; share of items with max abs target change > .1: 15 % / 41 % / 40 %; overall .8565 vs .900 on 11.9 % of the mix. Any Gen B difference is therefore "sharper BoolQ + softer HS2/NLI" as much as "teacher knowledge". Separately, **735 of 1,800 HelpSteer2 and 317 of 2,152 BoolQ KD targets have yes-mass inside [.2, .8]** (gold arm: 0), the zone where `band_gate="target"` (the default) switches the band penalty off (R9); if the Gen A winner carries `band_weight > 0`, the KD arm silently loses the penalty on 1,052 yes/no items. | streaming comparison of `train_r2` / `train_r3_gold` / `train_r3_kd` (scratch script, 50,000 rows); `src/mayaz/train/loop.py:38-39`; `src/mayaz/train/aux.py:60` (any value other than `"gold"` behaves as `"target"`) | High | High | Add a third arm, **permuted teacher**: the same builder with each task's teacher `p` shuffled within (task, gold) strata, so the marginal distribution of target shapes is identical to the KD arm and only the item-content link is removed (4 seeds, ~1 GPU-h incl. gating). Judge KD vs permuted for "teacher knowledge" and permuted vs gold for "smoothing". Set `band_gate: "gold"` explicitly in **all** Gen B arms (identical for the gold arm, whose targets are all outside the band). If budget forbids the third arm, pre-register that KD vs gold is confounded and report per-block noul results (HS2 vs BoolQ) separately. |
| S2 | Gen B gate tooling | The roadmap gate "noul balanced accuracy improves" has no criterion anywhere: `ratchet.py` has G1 slices (applies, condaqa, injection, needle, noise, ood, order, paws, wide_k), seed floors and calib-dev; the judge has `proxy_dev` (half-A **selection** score: intent, routing, ordinal, multi-hop, Q1/Q2) and calib-dev. The families where Gen B's relabelled blocks live (adequacy = HelpSteer2 val, fact = BoolQ val, NLI = WANLI test) are **outside the selection score** and appear only as diagnostics (`score_by_family`), with no floor, CI or ratchet rule; they are also in-distribution for the three relabelled blocks (Q5). Power: with 4 seeds per arm and seed SD ~1 pt, a recipe-mean difference below ~2 pt is not detectable, and the KD arm touches 12 % of items by TV ~.1. | `scripts/ratchet.py:11-13,94-112`; `scripts/v2_judge_generation.py:193-225`; `src/mayaz/proxy.py:19` (`SELECTION_FAMILIES`); `scripts/proxy_eval.py:9-11,63,74` | High | High | Before dispatch, write the Gen B gate as code and record it: (a) "noul balanced accuracy" = proxy `score_by_family` mean over adequacy + fact (+ NLI accuracy) on half A, recipe mean vs the gold arm's recipe mean with a seed floor (same rule as `proxy_recipe`), reported as in-distribution; (b) the transfer check = Gate 1 yes/no slices (paws, condaqa, applies, injection) failure rate (R15) and G1_others; (c) selection score, wide-K, calib-dev floors as today; (d) JevBench anchor only. State the minimum detectable effect (~2 pt) in the gate JSON so a null result is read as "no large effect", not "no effect". |
| S3 | Phase 1b gate (post hoc) | The OOF bar was lowered after the numbers were known. DeBERTa WANLI .713 (n 2,000, SE .010): z = +1.8 against .695, **-3.2 against .745**; Qwen HelpSteer2 .717 (n 1,800, SE .011): +2.1 / **-2.6**. So the pre-registered bar was missed decisively, not by noise, and the lowered one is passed marginally. ECE passes are also marginal (.047 and .0471 vs .05; bin noise ~.01). Teacher argmax disagrees with gold on 26.9 % (WANLI), 28.3 % (HS2), 11.0 % (BoolQ) of items; median p(gold) .77 / .66 / .91; the margin rule binds on 15.3 % / 8.8 % / 5.9 %. The roadmap records the lowering honestly (lines 115, 127). Risk for Gen B: on WANLI and HS2 the student is pulled toward a teacher that is right ~72 % of the time, with gold mass bounded below (.539 3-way, .65 binary), i.e. bounded softening toward the wrong option on ~1,050 items; this is exactly what S1's permuted control measures. | `doc/runs/phase1b_teachers.json`; `scripts/fit_dualteacher.py:12-16,32`; binomial SEs computed here; `kd_target`/`enforce_margin` arithmetic | Medium | High | Keep the engineer's pass but label the two gates "post hoc (exploratory)" in `phase1b_teachers.json` and the data report; pre-register the Gen B analysis per block; consider alpha per task tied to teacher quality (e.g. .5 for the BoolQ ensemble at .89, .65-.7 for WANLI/HS2 at .71-.72) as a *separate* future arm, never as a post hoc change to `train_r3_kd`. |
| S4 | Qwen negation pairing | The design claim "z = (z_std - z_neg)/2 cancels a content-independent yes-lean" does not describe what happened. On HelpSteer2 the negated ask is almost constant: Qwen answers "Yes" to "Is the statement false?" on 1.7 % of items (z_neg mean -15.9, sd 5.4), and the residual lean (z_std + z_neg)/2 **correlates with gold at .46**, so it is content, not bias. Cross-fitted balanced accuracy: paired .717, standard prompt alone .710, negated alone .665; on BoolQ paired .8775 vs standard .865. The lean is absorbed by the fitted bias (b = 9.97 on HS2, 1.0 sd of z; T = 7.6). After anchoring, the targets are symmetric (gold-false HS2 items carry yes-mass .189; gold-true carry no-mass .186), so the yes-rate .603 at threshold .5 does **not** inject a lean into training targets; it reflects a skewed p distribution (812 of 1,800 items in [.6, .8), 38.6 % of gold-no items above .5). | `qwen_raw.jsonl` aggregates (scratch script); `src/mayaz/teachers/prompts.py:14-21`; `calibrate.py:87-88`; report `qwen.hs2` | Medium | High | Document that pairing is a near-no-op on HS2 and a +1.2 pt gain on BoolQ; keep it (harmless) but drop the "cancels the lean" wording from the roadmap and docstrings. If Qwen is reused, test a balanced few-shot or a "True/False" ask on a 200-item dev slice before spending GPU time on two prompts. |
| S5 | PAWS fold leakage (teacher-eval only) | Folds are by `group` (one pair per group), but PAWS-Wiki builds several pairs from one source sentence: 67-99 OOF PAWS items per fold (418 of 2,359, 18 %) share a >= 20-char segment with a PAWS item in another fold, i.e. the fold model trained on a partner pair of the same sentence. WANLI, BoolQ: 0. `train_r2` already carries `meta.cgroup = "paws|<sentence-1 hash>"` but `assign_folds` ignores it. No label is affected (PAWS is never relabelled) and the gate is measured on the Gate 1 suite, which shares 0 segments with any training item; the OOF PAWS .940 is mildly optimistic. | scratch script (segment keys of OOF items vs training items per fold); `scripts/build_dualteacher_folds.py:59-72`; `src/mayaz/data/v2mix.py:127` | Medium | High | Fold by a segment-aware key (union-find over shared segment keys, or `cgroup` for PAWS) in any future cross-fit build; report the overlap count in `manifest.json`. |
| S6 | `fit_bias_temp` edge cases | The fixed fitter recovers (T 7.09, b 10.11) from synthetic wide logits with T 7, b 10, and raises on an anti-correlated score, but has no regularisation: on separable data it returns T 2.4e-4 (hard 0/1 probabilities, NLL clipped at 1e-6), on a constant score T 1e-12. Benign today (all four fits have T 5.5-7.9), a hazard for a near-perfect teacher/task. `np.exp` overflow warning during the Newton line search (benign). | `src/mayaz/teachers/calibrate.py:49-81`; scratch run | Low | High | Add a weak L2 prior on the slope (or a floor T >= 0.05 x sd(z)) and assert `T > 0.01 * sd(z)`; suppress the overflow with `np.logaddexp`-based p. |
| S7 | Kernel parity probe | The plan's smoke criterion "dynamic vs padded logit parity within 1e-3" is exceeded in the full run on 3 of 5 folds (max abs .0043, .0029, .0018; two folds 0.0). Not gated in code, only recorded. fp16 logits of magnitude ~5 have ulp ~.004, so 1e-3 was unrealistic; the observed bound is harmless. | `fold_*.json` `parity_max_abs_dynamic_vs_256`; `kaggle/dualteacher/deberta_crossfit.py:209-214` | Low | High | Make the probe an assert at a realistic bound (5e-3 in fp16, 1e-4 in fp32) so a real padding bug fails the fold instead of being logged. |
| S8 | Licence gate in code | `check_teacher_trainable` exists (`sources.py:287`) but is called only from tests; `prep_deberta.py` hard-codes the four pool sources and never checks them. MNLI is `teacher_train`, and I verified 0 MNLI rows in `train_r2`/`train_r3_*` and 0 non-commercial eval-only or pressure-set rows in the pool sources (PAWS, WANLI, BoolQ, MNLI train splits only). | `grep -rn check_teacher_trainable scripts src kaggle` (tests only); `kaggle/dualteacher/prep_deberta.py:29-38`; source counts over 50,000 rows | Low | High | Call `check_teacher_trainable` on the pool rows in `build_pool` (it is stdlib-shippable) and on `items.jsonl` in `build_dualteacher_folds.py`. |
| S9 | Plan fidelity, small | (a) The plan's pool exclusion names "the diagnose and sealed halves"; `held_out_files` has neither (they are not on this box; `find data -iname '*sealed*'` empty), the sealed halves were never read (good), and the only pool source they could overlap is PAWS, whose validation/test splits are excluded in-kernel. (b) The schedule ran fold0 on GPU 1 first and Qwen waited 1,907 s (both workers took folds at t = 101 s because Qwen's prep finished at 160 s); placement-independent outputs make this harmless, wall 2 h 09 min. (c) `scripts/kaggle_stage_v2train.stage_data` ships `report_train_<name>.json` only if it exists: no `report_train_r3_*.json` exists, so the Gen B data upload carries no build report; `train_r3.manifest.json` is not shipped either. (d) `teacher_probs.jsonl` and `train_r3_*.jsonl` are gitignored and hash-locked only via the manifest (as Q12 for the proxy). | `scripts/build_dualteacher_folds.py:85-89`; `summary.json` `jobs`; `scripts/kaggle_stage_v2train.py:33-38`; `data/mayaz_v2_17m/train_r3.manifest.json` | Low | High | (a) Record in the roadmap that diagnose/sealed are excluded by construction (external test splits) rather than by key. (c) Write `report_train_r3_gold.json` / `..._kd.json` (sha, counts, label-source profile) or have the stager ship `train_r3.manifest.json`. (d) Add the two r3 shas and `probs_sha256` to the Gen B generation spec so the judge records what was trained on. |
| S10 | Gate measurement details | The PAWS-suite gate (.947) is measured on the **5-fold ensemble** of calibrated distributions, while OOF labels come from single fold models; each single fold also passes (suite .934-.947, OOF .922-.947), so the conclusion holds. DeBERTa BoolQ OOF per fold ranges .809-.866 (fold 0 lowest). The BoolQ agreement suite has gold yes-rate .6215 (BoolQ validation) while the training block is balanced to .5502 (`balance_yes`); the yes-gap gates compare each set to its own gold rate, so this is correct, but the suite's "bal acc .859/.879" is on a different prior than the OOF .844/.878. | `scripts/fit_dualteacher.py:96-106`; `fold_*.json` `bal_acc`; report `agree` | Low | High | Report the per-fold suite range next to the ensemble number; note the prior difference in the report. |
| S11 | Second-order cross-fit | The ensemble weight for fold k is chosen by NLL on the other folds' Qwen probabilities, which were calibrated with (T, b) fitted on folds including k. Two parameters plus an 11-point grid on ~1,700 items: negligible, but not strictly "never fit on the fold it is applied to". Same for DeBERTa T (fitted on `cal` inside the training side: correct). | `scripts/fit_dualteacher.py:118-119,155-156` | Low | High | Nest the Qwen (T, b) fit inside the w cross-fit (fit (T, b) on folds != k, j for each inner fold) or accept and document. |
| S12 | Tokenizer warning | `prep_deberta` logs transformers' "incorrect regex pattern ... fix_mistral_regex" warning for the DeBERTa tokenizer (a spurious warning in the Kaggle transformers build); mitigated by the shipped check: 0 fast-vs-sentencepiece mismatches on 1,001 probe rows, fast tokenizer kept. The checkpoint loaded is the base MLM (`lm_predictions.lm_head.dense.weight` unexpected), i.e. not an NLI-tuned DeBERTa, as the plan requires. | `runs/phase1b/full/logs/prep_deberta.log`; `tokenizer.json`; `fold0.a0.log` load report | Low | High | None needed; keep the probe. |

Verified as claimed (no finding): cross-fit integrity per fold (train ids = n_fit + n_cal, OOF ids = fold items, 0 in
own training ids, 0 wrong-fold, 0 group overlap, pool-row-id vs OOF-row-id hits 0, pool identical across folds: MNLI
8,781, PAWS 8,000, WANLI 8,000, BoolQ 5,219 after top-up); HelpSteer2 items in no DeBERTa training set; both
agreement suites: 0 shared segments and 0 exact state matches with any teacher-training item, 0 suite ids in the
pool or the items; exclusion keys (78,907 local, 125,146 with the non-train splits in-kernel) cover 100 % of fold
items and every state with a >= 20-char segment in V1 calib_dev/calib_holdout/test and V2 calib_dev/calib_holdout/
test; Gate 1 PAWS suite is PAWS-Wiki `labeled_final` validation (`build_gate1.py:6,203`) and the BoolQ suite is V1
eval (BoolQ validation), so the roadmap's "PAWS dev" gate is what was measured; Qwen scored exactly the 3,952 items
with `"qwen"` in `teachers` plus the 2,000-item suite, 0 duplicates, 0 bounded rows, 4 + 4 disjoint Yes/No token ids,
`max_model_len` 4,444 >= longest prompt 4,428, prefix caching on, vLLM 0.6.6.post1 pinned; report reproduction:
`fit()` on the raw files gives the same `teacher_probs.jsonl` sha256 (2984226f...) and the same report (only JSON
int-vs-string fold keys differ); my independent ECE / balanced accuracy / yes-rate agree to 4 dp and sklearn's
logistic fit agrees with `fit_bias_temp` to |dp| <= 1e-4; fidelity contract in the full run: 5 folds, 30,000 pool,
2 epochs (1,978-1,990 steps = 2 x n_fit / 32), max_len 256 (1.1 % of rows at the cap), phys 8 x accum 4 = 32,
lr 6e-6 / LLRD .9 / head 5e-5 / warm-up 10 %, cal 9.6-10.1 %, seed 1000 + k, `smoke: false`; AMP: 0 NaN steps,
3-4 skipped scaler steps per fold (0.2 %); peak 12.6 GiB per fold, 14.8 GiB Qwen; GPU busy share .969 / .977;
retry semantics (`Scheduler`: requeue once at the queue head, attempt 1 = half batch + double accumulation +
gradient checkpointing, second failure recorded while others continue, non-zero exit) not exercised in the full run
(all attempt 0); `kd_target` margin parameter default unchanged (`MARGIN` .15) and Phase 1b passes .3; `relabel_block`
refuses a teacher target on any other block (test); the 7 orphan BoolQ noise views get smoothed gold in both arms
(4301e9f) and 58 views copy their original; `meta.label_source` profile r2 -> gold -> kd as in the manifest
(219 `teacher_gold_mix` base BoolQ items also moved to gold); TEACHERS pinned (`deberta-v3-large` 64a8c8ea MIT,
`Qwen2.5-14B-Instruct-AWQ` 53953585 Apache-2.0); Kaggle dataset and kernel `isPrivate`/`is_private`, 2 x T4, owner
from `MAYAZ_KAGGLE_USER` (test); R11-style Qwen exposure note present in the report; `sha256sum -c
research/IMMUTABLE.sha256` 24/24 OK; `git diff 601d29b^..HEAD` on `ratchet.py`, `gate1.py`, `proxy_eval.py`,
`v2_judge_generation.py`, `mayaz/eval`, `train/loop.py` empty; `pytest -q` 435 passed (2 min); `ruff check .` clean;
0 `Co-Authored-By` / `Claude-Session` trailers in the 22 commits.

## 3. Status of prior items that matter before Gen A / Gen B

| Item | Status | Where |
|---|---|---|
| Q1 proxy in kernel + judge, promotion on A | Closed | d0fbcff (`run_v2gen.py:136`, `run_v2gate.py:75`, `proxy_recipe`, `pick_recipe` refuses without proxy) |
| Q2 balanced noul proxy score | Closed | 326cfa2, `mayaz/proxy.py` |
| Q3 Gate 0.4 statistics | Closed as a tool; gate is **FAIL / provisional** (selection-score reliability .61) | b2efb17, ef45a83, eeab61e, `gate_0.4_r2.json` |
| Q4 MuSiQue distractors | Closed | 03bd12a |
| Q5 in-training vs unseen proxy families | **Open**; now load-bearing for Gen B (S2) | selection score excludes adequacy/NLI/fact, but Gen B's noul gate would read exactly those |
| Q6 / Q7 latency, gate label | Open (no new microbench) | - |
| Q8 MinHash against train/Gate 1/eval | Open | `build_proxy_dev.py:243-256` (`near` still calib + JevBench only) |
| Q9 / P9 soup-vs-soup | Open | no soup mode in judge or ratchet |
| Q10 / R17 v2train backbone pin | Open (v2gen path pinned, used by Gen A/B) | `kaggle_stage_v2train.py:57` (job without revision); `kaggle_stage_v2gen.py:83` (pinned) |
| Q11 roadmap fidelity | Open | roadmap line 54 still "Spearman rho >= 0.6"; Phase 1b and Gen B sections are accurate |
| Q12 proxy files unlocked | Open; same pattern for `train_r3_*` and `teacher_probs` (S9d) | `research/IMMUTABLE.sha256` has no proxy entry |
| Q13 JSON-state selection | Open | - |
| Q14 barrier gate power | Open (Gen A re-measures) | - |
| P24 `band_gate` validation | **Open**: unknown config *keys* raise (`TrainConfig(**cfg)`), unknown *values* do not; `"glod"` trains the target gate | `run_v2_candidates.py:67`; `aux.py:60` |
| P25 bench copied on promotion | Not re-verified in this scope | `v2_judge_generation.py:55` |
| R9 band penalty on gold | Code closed (opt-in); **must be set in Gen B** (S1) | `loop.py:39` default `"target"` |
| R11 teacher exposure disclosure | Closed for Qwen (report note); DeBERTa base MLM confirmed | `phase1b_teachers.json` `note` |
| R13 / R14 ANLI, licences | Closed; MNLI `teacher_train` only, 0 rows in any mix (S8 for the missing runtime call) | `sources.py:33-49` |

## 4. Before Gen A dispatch (Gen A does not depend on Phase 1b)

- Gen A has not run (no `judged_gA*`; last judged generation g9). Nothing in Phase 1b blocks it.
- Validate `band_gate` values in the stager (P24, five lines): Gen A's second arm is defined by `band_gate: "gold"`
  and a typo silently trains the baseline behaviour.
- Confirm the fused `v2gen` path (pinned backbone) is the one staged, not `v2train` (Q10).
- Gate 0.4 is provisional/FAIL on reliability: treat Gen A's proxy readings as the re-test the plan calls for.

## 5. Before Gen B dispatch

1. **S1**: add the permuted-teacher control arm (or record the confound as a pre-registered caveat); set
   `band_gate: "gold"` in every Gen B arm; both arms inherit the Gen A winner's recipe, with `train_file`
   `train_r3_gold.jsonl` / `train_r3_kd.jsonl` (the stager's `train*.jsonl` glob and `train_file` key already allow it).
2. **S2**: implement and record the Gen B gate (noul balanced accuracy on adequacy + fact + NLI half A with a seed
   floor, Gate 1 yes/no failure rate, selection score, wide-K, calib-dev, JevBench anchor) **before** results exist;
   write the minimum detectable effect into the gate JSON.
3. **S3**: mark the two OOF gates "post hoc" in `phase1b_teachers.json` and the data report; pre-register per-block
   analysis (HS2, BoolQ, WANLI).
4. **S9c/d**: ship a build report for the r3 files and record `train_r3` and `probs` shas in the generation spec.
5. Keep `research/IMMUTABLE.sha256` untouched (24/24 OK today); no evaluator changes are needed for 1-4 except the new
   judge criterion, which is a judge (not locked-evaluator) change and should be shown as a diff first.

## 6. Counts

Critical 0, High 2 (S1, S2), Medium 3 (S3, S4, S5), Low 7 (S6-S12).
