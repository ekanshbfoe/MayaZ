# MayaZ — project state
Updated: 2026-10-29 · Phase: V2 17M closed (champion g20-nodrop-s4) → V2 32M · Next: 32M RSS bench at 512 positions (Kaggle CPU), then the 32M plan

Blueprint: approved 2026-10-11 (Master Blueprint v1). User cleared P0–P3 (P1, P2 approved 2026-10-11; >3 h Kaggle override granted for P3).

## Locked decisions (change only with user approval)
- Backbone `jhu-clsp/ettin-encoder-32m`; parallel option layout; reserved `<OPT>`/`</OPT>` boundary tokens;
  explicit position-id window mask; 1-layer masked head; boundary pointer/bilinear readout; final LayerNorm
- v1 = one question per forward pass; single-model tournament above ~20 options (no separate shortlister)
- Fallback to `ettin-encoder-68m` only if 32m misses 0.77 on typed-decisions test
- Loss: soft cross-entropy only (no RL); temperatures per (type × bucket {2,3–5,6–20,21+}), clamp [0.5, 5.0],
  fitted on the served (INT8 ONNX) logits
- Data: $0 plan — public datasets + open-weight teacher on Kaggle free GPU. No paid API calls.
- Training length: 3 full epochs (~135k samples seen). Validate on the internal 5% calib split every 20k
  samples (20k, 40k, 60k, 80k, 100k, 120k, final); log accuracy, soft-CE and Brier at each in this file.
  Judge plateau only after all 3 epochs; if accuracy is still climbing, pause and ask about more data.
  Headline ≥ 0.77 gate is measured on the official typed-decisions test split.
- P3 error extraction: after the 60k run, full eval; every validation item with a wrong argmax or severe
  under-confidence on gold (p_student(gold) < 0.5 · p_teacher(gold), approved) goes to `data/v1_failing_edge_cases.json`
- P3 exit is a hard approval gate: present the full 20k-step validation curve; never start P4 automatically. If accuracy
  plateaus below 0.77, research and propose zero-cost soft-label strategies for the failing cases (free-tier
  compute only — Kaggle/Colab — and open-weight, MIT-compatible models), then wait for the user's decision
- Export: ONNX opset 17, weight-only INT8 MatMulNBits (accuracy_level ≤ 1); gate ≥95% argmax vs PyTorch,
  ≥99% vs fp32 ONNX target; ship fp32 or INT8, whichever is faster inside 400 MB RSS
- Serve: FastAPI + onnxruntime, no torch, intra_op_num_threads=1; Render free 512 MB / 0.1 vCPU; model < 150 MB
- Licence: MIT. Repo: private GitHub `ekanshbfoe/MayaZ`, flipped public at Phase 7 (needs user go-ahead)
- Commits: atomic, one logical change per commit; no Co-Authored-By / tool attribution trailers

## Milestones
### P0 Foundation
- [x] M0.1 git init, .gitignore, MIT LICENSE
- [x] M0.2 venv, pinned requirements-dev.txt, pyproject (slow/gpu markers), ruff
- [x] M0.3 PROJECT_STATE.md, tests/ layout, fixtures folder
### P1 Data ($0)
- [x] M1.0 Eval harness + baseline table (Laya 0.766, Jev published numbers)
- [x] M1.1 Item schema + validator, tests against fixtures first
- [x] M1.2 Bucket matrix + dataset→decision renderers + label descriptions
- [x] M1.3 Kaggle teacher-labelling notebook
- [x] M1.4 Pilot (500 items) — parse 100%; disagreement 21% > 15% gate, accepted with diagnosis (see run log)
- [x] M1.5 Full labelling run — 29,638/29,638 rows, 0 errors, 1.6 GPU-h
- [x] M1.6 Dedupe + group split (90/5/5) + REPORT.md (`doc/DATA_REPORT_v1.md`)
- [x] M1.7 Private Kaggle dataset `oceanhave/mayaz-v1` (20 files, sizes verified)
### P2 Architecture
- [x] M2.1 render_item(): parallel layout + position-id window mask
- [x] M2.2 Backbone loader (own ModernBERT-compatible encoder, HF parity) + tiny config
- [x] M2.3 Boundary pointer / bilinear readout
- [x] M2.4 1-layer masked head + final LayerNorm + masked softmax
- [x] M2.5 Permutation equivariance incl. past the 128 window (with negative controls)
- [x] M2.6 Real-weights smoke check (fp16-autocast gpu test runs on Kaggle in P3)
### P3 Training
- [x] M3.1 Soft-CE loss + train loop (overfit-16 test, no-RL test)
- [x] M3.2 Kaggle runner (GPU-tier pre-flight, calib-only validation)
- [x] M3.3 Smoke run ≤ 15 min (148 s; loss 1.48 → 1.05)
- [x] M3.4 Full 3-epoch run, validation every 20k samples (accuracy, soft-CE, Brier logged here)
- [x] M3.6 Eval report (`doc/EVAL_REPORT_v1.md`): test 0.781; typed-decisions 0.732 (< 0.77 → 68m fallback); shuffle flips 0.03%
- [x] M3.7 Failing edge cases → `data/v1_failing_edge_cases.json` (583 of 2,538)
- [ ] M3.8 Exit gate: validation curve to user; if plateau < 0.77, zero-cost soft-label plan; wait for decision
### v2 (open-weight teacher: Cleanlab OOF cleaning + minimal pairs; plan approved 2026-10-11)
- [x] V2.0 Freeze v1 baseline (`doc/runs/v1_baseline.md`: tag + private release + private Kaggle dataset, sha256 verified)
- [x] V2.1 Split calib into calib-dev / calib-holdout; re-score v1 on both halves
- [x] V2.2 5-fold out-of-fold students (Kaggle)
- [x] V2.3 Cleanlab label issues + relabel selection (~8k rows) + `doc/CLEAN_REPORT_v2.md`
- [ ] V2.4 Open-weight relabel on Kaggle (pilot → pass A logprobs → pass B judgement) + teacher temperature
- [ ] V2.5 Arbitration (R1–R6, SORD) → `data/mayaz_v2`
- [ ] V2.6 Minimal pairs: generate, blind-verify (other model family), dedupe, leakage filter
- [ ] V2.7 Training: item weights, aux target, extra metrics, greedy soup
- [ ] V2.8 Experiments E0/E1/E3/E5/E7/E10; v1 vs v2 on calib-holdout → user
### P4 Export and deploy
- [x] M4.1 ONNX fp32 export + parity (100%, max |Δlogit| 3e-5; `doc/EXPORT_REPORT.md`)
- [x] M4.2 Weight-only INT8 + gate (99.1% vs PyTorch, 91.7 MB)
- [~] M3.5 Temperatures on fp32 served logits: test ECE 0.044 overall; buckets 3–5 (0.067) and 21+ (0.057) miss ≤ 0.05
- [x] M4.3 Constrained benchmark (cgroup 512 MB / 10% CPU): fp32 ships, p50 1.5 s, peak 353 MB
- [x] M4.4 FastAPI server (no torch; parity, limits, banned-import tests)
- [x] M4.5 Constrained gate via cgroup (`server/DEPLOY_REPORT.md`); Docker image size not measured (no Docker)
- [ ] M4.6 Render deploy (gate) — needs Render account connection + model token in the dashboard

## Open questions for the user
- (none)
## Decisions log
- 2026-10-11 User: freeze the 0.788 v1 baseline before any new experiment; test split still not evaluated. v2 plan
  approved (from `doc/Research/MayaZ_32M_Using_a_Frontier_API…md`) with a **$0 open-weight teacher**: Apache-2.0
  models on Kaggle free GPUs replace the doc's paid-API tiers. Calib is split into calib-dev (selection) and
  calib-holdout (reporting only, never sent to a generator). Architecture, param count and soft-CE stay locked.
  Stop rule: if cleaning + minimal pairs add < 2 pp on calib-holdout, stop and report.
- 2026-10-11 User approved P2 (512-position / 1,536-token dual limit; fp16 test as Kaggle pre-flight), pushed
  main to the private repo, cleared P3 with a >3 h Kaggle override. Checkpoints stay at every 20k training
  *samples* (the user's earlier clarification: 20k … 120k, final ≈ 134k). Test split and typed-decisions
  benchmark are not evaluated until the user has seen the validation curve.
- 2026-10-11 Options are not re-shuffled per epoch: the model is permutation-equivariant (P2), so it cannot
  change any gradient.
- 2026-10-11 P2 design details: (a) own ModernBERT-compatible encoder (`mayaz.model.encoder`, HF parameter
  names) so position ids and both attention masks are explicit and the window is measured in position ids —
  matches transformers 5.19 to 1e-5 on sequential input; (b) option boundaries are the tokenizer's existing
  `[unused0]`/`[unused1]` slots inserted as ids, so no embedding rows are added and option text cannot forge
  them; added-token strings in user text are escaped; (c) "max_len 512" is the *position span* (shared tokens
  + longest option); total sequence length is capped separately at 1,536 tokens, so options keep up to 48
  tokens each even at K = 64 (common cap shrinks to ≥ 8 only when needed); question cap 64, state floor 128;
  (d) no scorer bias and no bias on the option LayerNorm (constant across options → zero gradient).
- 2026-10-11 User approved P1: 22.6% disagreement gate exception (label noise in subjective tasks; blended
  target keeps gold dominant); 512-token context truncation with option text kept intact; NC/unlicensed
  eval-only sets stay private and are excluded from every Phase 7 public artifact; push to GitHub once the
  P2 architecture tests pass.
- 2026-10-11 User: validation curve on the 5% calib split, headline gate on typed-decisions test; 3 full epochs
  with checkpoints every 20k samples; plateau judged after epoch 3; under-confidence rule approved; no
  co-author trailers on commits (pre-existing ones stripped before first push).
- 2026-10-11 Licence gate: train only on apache/mit/cc-by/cc-by-sa sources. toxic-chat (CC-BY-NC), DAIR Emotion
  (research-only), AG News / SST-5 / RAGTruth (no stated licence) are eval-only or excluded.
- 2026-10-11 Teacher = jaredpalmer/kev-4b (Apache-2.0); Kev-9B needs ~22 GB, more than one T4.
- 2026-10-11 Disputed teacher labels: target = 0.5·teacher + 0.5·one-hot(gold) instead of uniform smoothing,
  which keeps the teacher's confusions and guarantees gold is the argmax.
- 2026-10-11 Subset targets = teacher distribution over the full option set, restricted and renormalised. One
  teacher pass per row then serves every bucket.
- 2026-10-11 Option text for large intent sets = humanised label name (how Jev was benchmarked on Banking77).
- 2026-10-11 Metrics: KL and Brier match the typed-decisions card exactly; accuracy splits ties (card's tie rule
  is undocumented), so card-comparable only for tie-free models.
- 2026-10-11 P3 directive: checkpoints are 20k/40k/60k training samples (resolves the steps-vs-items question);
  failing edge cases saved after 60k; P3 exit is a hard gate with a zero-cost soft-label plan if < 0.77.
- 2026-10-11 Blueprint v1 approved; $0 data plan; MIT; private repo; 32m + single-model tournament.
- 2026-10-29 V2 17M phase closed by the engineer: g20-nodrop-s4 crowned champion (`research/v2-17m/champion.json`);
  victory rule (.584 on JevBench) not met; calib-holdout spent; next phase 32M per the amendment in
  `doc/V2_17M_ROADMAP.md` (RSS bench at 512 positions first, a 32M plan approved before any GPU run).
## Run log (validation output, pasted)
- M0.2: `pytest -q` → 1 passed; `ruff check .` → All checks passed
- M1.0: Uniform on typed-decisions test → KL 0.4445, Brier 0.2382 (card 0.444 / 0.238)
- M1.2 rows: 35,825 train rows (29,825 need teacher), 27,382 eval rows; boolq lost 520 rows to eval passage overlap
- M1.4 pilot 1 (Kaggle 2×T4, fp16, 1 server, concurrency 8): 152/500 labelled, 348 HTTP 500 from 402 CUDA OOMs.
  On the 152: disagreement 23% (amazon_reviews 14/40, aegis 7/42). p50 1.57 s/request. Fixed in run_teacher.py.
- M1.4 pilot 2 (2 servers × concurrency 2): 500/500 labelled, 0 errors, 0 OOM, 3.73 rows/s, p50 0.96 s, startup 190 s.
  Disagreement 22.2% overall: go_emotions .54, prompt_injections .44 (German rows), amazon .34 (all adjacent
  stars), massive .27, clinc .24, cfpb .19, aegis .17, snli .17, banking77 .14, boolq .12, jailbreak .07,
  dbpedia .00. Examples inspected: label mappings correct; causes are source label noise, ordinal noise and the
  English-only teacher. Dropped German prompt-injection rows (546 → 359); remaining pilot disagreement 21.0%.
  GATE EXCEPTION: proceeded because the gate's purpose (catch renderer bugs) is met; disputed rows get
  0.5·teacher + 0.5·gold so gold stays the argmax. Flagged to the user.
- M1.5 launched: 29,638 rows, est. 2.2 GPU-h (< 3 h gate); weekly GPU used before launch 0.16 h of 30 h.
- M1.5 full (Kaggle 2×T4, fp16, 2 servers × concurrency 2): 29,638/29,638 labelled, 0 errors, 0 OOM,
  5.03 rows/s, 5,893 s labelling + 195 s startup
- M1.6: 49,585 items (train 44,562 / calib 2,538 / test 2,485); min bucket 4,983; min calib bucket 265;
  0 invalid; gold position mean 0.499; gold uniquely longest 0.288; tokens p50 96 / p95 373; 940 over 512 (1.9%);
  disagreement 0.2255 → gates pass except disagreement (exception above)
- M1.7: `kaggle datasets create` → status ready, private; 20 files, byte sizes equal local
- P2 fast tier: 142 passed in 24 s; slow tier `pytest -m slow tests/model`: 8 passed; full `-m "not gpu"`:
  151 passed in 66 s; ruff clean
- M2.6: encoder 31,883,136 params (embeddings 19,341,312) + head 1,994,112 = 33,877,248; fp32 135.5 MB,
  weight-only INT8 est. 91.9 MB; real-weights parity vs transformers max |Δ| 6.3e-4 at scale 46 (rel 1.4e-5)
- M2.6 control: option reversal moves probabilities by 3.6e-2 with sequential positions vs 2.1e-7 with the
  parallel layout (Ettin weights, ~450-token state, K = 5)
- M3.3 smoke (Kaggle T4, torch 2.11.0+cu128, tokenizers 0.23.3): pre-flight `-m gpu` 2 passed, renderer/loss/
  data 22 passed; 200 steps × 64 = 12,800 samples in 62 s; loss (10-step mean) 1.482 @10 → 1.048 @200
  (0.71×); no NaN; calib after 12.8k samples: acc 0.649, soft-CE 1.032, Brier 0.210, ECE 0.064
- M3.4 full (Kaggle T4, kernel oceanhave/mayaz-train-full, 706 s, 2,091 steps × 64, 3 epochs; pre-flight 2 + 22
  passed). Validation = internal calib split (2,538 items). Final checkpoint `ckpt_133686.pt`
  sha256 e9b237d0…edeba. Metrics: `doc/runs/v1_full_metrics.json`.

  | samples | epoch | train loss | val accuracy | val soft-CE | val Brier |
  |---|---|---|---|---|---|
  | 20,032 | 1 | 1.1512 | 0.6651 | 0.9839 | 0.1908 |
  | 40,000 | 1 | 0.9483 | 0.7291 | 0.9029 | 0.1508 |
  | 60,050 | 2 | 0.8631 | 0.7508 | 0.8713 | 0.1351 |
  | 80,018 | 2 | 0.8027 | 0.7758 | 0.8466 | 0.1216 |
  | 100,004 | 3 | 0.7759 | 0.7821 | 0.8460 | 0.1229 |
  | 120,036 | 3 | 0.7315 | 0.7872 | 0.8420 | 0.1186 |
  | 133,686 | 3 | 0.7350 | 0.7880 | 0.8414 | 0.1184 |

  typed_decisions items inside the calib split (n = 270): 0.570 → 0.563 → 0.631 → 0.704 → 0.770 → 0.798 → 0.783.
  Final val ECE 0.071 (uncalibrated; per-bucket temperatures come in P4). Failing cases: 583 (538 wrong argmax,
  440 under-confident; 267 on disputed items) → `data/v1_failing_edge_cases.json`.
- V2.1 calib halves (by group): calib_dev 1,315 / calib_holdout 1,223. v1 from saved predictions (full calib
  re-score reproduces 0.7880): calib_dev acc 0.7905, soft-CE 0.8202, Brier 0.1149; calib_holdout acc 0.7854,
  soft-CE 0.8643, Brier 0.1223 (`doc/runs/v1_calib_{dev,holdout}_scores.json`). The +2 pp stop rule is measured
  against 0.7854 on calib_holdout.
- V2.2 OOF (Kaggle T4, kernel oceanhave/mayaz-train-oof, 2,768 s for 5 folds × 3 epochs): 44,562 items and 26,632
  full-option probe rows each predicted once by the fold model that did not train on it. Fold models (80% of
  train): calib_dev acc 0.761 / 0.781 / 0.770 / 0.775 / 0.765; held-out-fold item acc 0.758–0.772.
- V2.3 Cleanlab (`doc/CLEAN_REPORT_v2.md`): 19.4% of probe rows flagged (amazon .42, go_emotions .38, boolq .28,
  cfpb .20, snli .19); 8,000 rows selected for relabelling. Manual check of 24 flagged rows: ~5 real gold errors,
  the rest student errors, so pruning needs every signal to agree (R4).
- V2.4 pilot 1 (240 rows): vLLM unusable (kaggle-vllm 0.2.0 pins torch 2.10.0; Kaggle ships 2.11.0); Qwen3-8B via
  transformers matched gold 0.679 vs Kev-4B 0.796, with letter coverage ≈ 0 (the "Answer:" prefill was misread).
  Pilot 2 (exact full-vocabulary letter logprobs): Qwen3-8B OOM (full-sequence logits); Qwen3-14B nf4 coverage 1.0
  but gold match 0.708 with a strong letter-A preference (e.g. racehorse → Company 0.99 in forward order,
  WrittenWork 0.87 reversed: both letter A). Under investigation before any full pass.
- V2.4 diagnosis (Kaggle diagnose runs): not padding, batching or fp16 (batch-1, batched and explicit position ids
  all equal; fp32 compute no better). Cause: prompt layout. With thinking off, Qwen3 anchored on letter A when the
  instructions sat in a system turn and the options came before the input. Fix: one user turn, input before options.
- V2.4 pilot 3 (Qwen3-14B nf4, same 240 rows): gold match 0.746 vs Kev-4B 0.796, coverage 1.0, forward/reverse
  argmax agreement 0.846, judge JSON parse 180/180 (gold_defensible yes 142 / no 32 / borderline 6), 0.91 rows/s.
  Weakest: go_emotions .30, amazon .50, aegis .60, banking77 .65 (20-candidate cap). Full pass A (8,996 rows)
  launched as kernel `oceanhave/mayaz-relabel-passa`.
- 2026-10-11 23:50 User (verbatim): "I approve the Kaggle push. Please proceed with launching the Phase 3 test-split
  evaluation job on Kaggle" and "While I am asleep tonight, you have my full blanket permission ... to finish the
  entire pipeline (Pass A, Pass B, Greedy Soup, Phase 3, and Phase 4). Do not pause or wait for my approval".
  Test split (M3.6) evaluated once for the frozen v1 checkpoint; never used for v2 selection. Local heavy jobs run
  under a thermal guard (pause at 85 °C, resume at 72 °C).
- M3.6 (Kaggle `mayaz-train-heldout`, once, user-approved): internal test 0.7815 (CI 0.765–0.797); typed-decisions
  0.732 (CI 0.712–0.751), KL 0.136, Brier 0.074; shuffle flips 2/7,455. Locked rule triggered: 68m fallback runs
  added to the V2.8 job. Full table in `doc/EVAL_REPORT_v1.md`.
- M4.1–M4.5: fp32/INT8 gates pass (99.1% INT8 vs PyTorch); constrained server bench fp32 p50 1.50 s / p95 5.31 s,
  peak 353 MB, INT8 p50 2.25 s, peak 304 MB → fp32 ships. Private release `v1-onnx` holds both models.
- 2026-10-12 01:40 V2.4 pass A done: 8,996/8,996 rows, 0 errors, 8,215 s. Teacher argmax = gold on the 8,000
  selected rows: boolq .80, snli .64, clinc150 .60, aegis .52, massive .47, cfpb .41, amazon .35, banking77 .34,
  go_emotions .22 (these are the hardest rows by design). Contested (flagged or teacher ≠ gold) = 6,527.
  Pass B narrowed to the 4,109 teacher ≠ gold rows (the judge only changes R3/R4/R5 there; for teacher = gold rows
  it could only demote R1/R2 to R3). Reason: GPU budget (7.9 h used of 30 h; 20 h gate). Kernel
  `oceanhave/mayaz-relabel-passb`, judge_n 2.
- 2026-10-12 05:35 V2.4 pass B done: 4,109 rows, 8,217/8,218 judgements parsed, 0 errors, 13,301 s.
  V2.5 build_v2: 43,823 items (739 pruned by R4), 10,734 retargeted; mean gold target 0.714 → 0.790.
  Teacher temperatures: choice 4.76; noul and score hit the 8.0 grid ceiling (the 14B is very over-confident on
  those). test / calib_dev / calib_holdout byte-identical to v1. GPU used 15.6 h; generate still running
  (11 h budget).
- 2026-10-12 06:05 User (verbatim): "I choose Option 2. Start the v2 training job right now using the cleaned
  dataset so we stay under the 20-hour quota. Let the minimal-pairs generator finish in the background".
  V2.8 kernel `oceanhave/mayaz-train-exp` launched (datasets mayaz-code, mayaz-v2, mayaz-v1-baseline): E0 x2, E3 x3,
  E7, F68_v1, F68_v2, greedy soup; E5 auto-skips (no train_gen yet).
- 2026-10-12 06:10 V2.6 generate done: 991 seeds, 0 errors, 17,722 s → 8,150 variants parsed, 7,725 after dedupe.
  Leakage (word-5-gram Jaccard >= 0.3 vs test/calib/eval): banking77 5.7% (> 5% stop), others <= 2.4%.
  Decision: banking77 variants dropped entirely (`collect --drop-leaky`) instead of regenerating (GPU budget);
  7,534 variants to verify. Verify job (phi-4 nf4, 7,774 rows incl. 240 controls, ~2 GPU-h) staged, NOT pushed:
  per the user it is a backup used only if v2 needs it, and it would take the week past 20 h.
- 2026-10-12 08:40 V2.8 exp job done (8,200 s). calib-dev accuracy: v1 baseline .7905; E0 (v1 recipe, new seeds)
  .7791/.7844 (mean .7817); E3 (v2 targets) .7757/.7821/.7871 (mean .7816); E7 (5 ep) .7825; greedy soup kept only
  v1 (.7905); F68_v1 .8335; F68_v2 .8247. → The v2 targets give no gain on either backbone (E3 mean = E0 mean);
  the v1 baseline was a lucky seed (+0.9 pt over the E0 mean).
  select_v2: only the 68m runs are eligible; winner F68_v1. calib-holdout (once): F68_v1 .807 (CI .784–.828) vs
  v1 .785 (CI .762–.808), gain +2.17 pt, stop rule not triggered; soft-CE .814 vs .864, Brier .093 vs .122,
  ECE .072 vs .070 (raw). Per source: boolq +9.9, typed_decisions +7.3, snli +6.1, clinc150 +4.2;
  go_emotions −4.2, jailbreak −3.6 (1 of 28 items), prompt_injections −14.3 (1 of 7 items).
  68m feasibility (size / latency on 0.1 vCPU) being measured. Full table: doc/runs/v2_selection.json.
- 2026-10-12 09:30 68m feasibility (F68_v1). Export: fp32 ONNX 273.9 MB, 100% argmax vs torch; INT8 151.8 MB
  (> 150 MB), 99.5% vs torch, acc .8025 → .7975 (2/400 items; "within 0.5 pt" gate misses by rounding).
  Server bench, INT8, cgroup 512 MB / 10% CPU, 100 requests: p50 6.5 s, p95 18.2 s (bucket 21+ p50 11.2 s);
  VmHWM 429 MB (> 400 MB budget); startup 17.5 s; parity exact. 32m fp32 for comparison: p50 1.5 s, p95 5.3 s,
  peak 353 MB. → 68m is +2.2 pt but ~4x slower and over the memory budget: user decision.
  Files: doc/runs/v2_68m_{export_report,bench_int8}.json.
- 2026-10-12 11:05 Family plan approved (rev 2: K3 first; single-service Render; embed4 all tiers; web for all tiers).
  K3 (68M held-out, once): internal test .8133 vs v1-32m .7815 (+3.18 pt, paired 95% CI +1.81..+4.59);
  typed_decisions .7635 vs .732 (+3.15, CI +1.40..+4.85); non-subjective eval micro .809 vs .737. No calib→test drop
  (.807 → .813). Decision rule met → distillation proceeds. 68M still misses typed-decisions 0.77 (by 0.65 pt).
  Shuffle flips 1/7,455. Report: doc/EVAL_REPORT_68m.md.
- Step 4: embed4 on 32m: 29.4 MB (from 91.7 INT8 / 129.5 fp32), accuracy .775 = .775, but agreement vs fp32 96.0%
  (< 99%) and mean |dp| .028 (> .02): misses two gates at block 32; block 16 next.
- Step 6: web/ (onnxruntime-web 1.30.0, @huggingface/tokenizers 0.2.0) parity on 32m INT8, 203 items incl. edge
  cases: tokens identical, argmax identical, max |dp| 2.6e-6, Node WASM p50 543 ms.
- 2026-10-12 11:45 Step 4 (embeddings): embed4 (4-bit GatherBlockQuantized) misses the >= 99% vs fp32 gate on both
  tiers (32m 96.0% at block 32 / 96.75% at 16, acc −0.5 pt at 16; 68m 98.0% / 98.25%). Added embed8 (int8 rows,
  per-row scale, standard ops only): 68m 78.2 MB (from 152), 99.5% vs fp32 = INT8 alone, all gates pass;
  32m 36.5 MB, 98.75% at n = 400 = INT8 alone (embeddings add no error); n = 1000 re-gate running.
- K1 done (Kaggle `mayaz-train-teacher`, 1,863 s): T-in train acc .928 (in-sample), calib-dev .833;
  T-cf half teachers held-out .783 / .789 (calib-dev .786 / .806). build_distil (α .5, τ 2): mean gold target
  .781 → .690 (kd_in) / .663 (kd_cf); teacher argmax ≠ gold 7.2% (in) / 21.4% (cf). K2 launched
  (`mayaz-train-students`, dataset mayaz-kd). GPU 18.3 h used before K2.
- 2026-10-12 12:30 32m embed8 re-gated on 1,000 items: 98.9% vs fp32 (INT8 alone 99.1%) → misses 99% by 1 item;
  not accepted (32M keeps serving fp32, which is also faster). 68M served = INT8 + embed8 (78.2 MB): temperatures
  fitted (holdout ECE all .029; buckets 2 .039, 3-5 .054, 6-20 .059, 21+ .076); bench 512 MB / 10% CPU, 200 req:
  p50 6.35 s, p95 17.7 s, peak 367 MB (budget 400), RSS +12 MB from request 50 to 200, parity exact, startup 16 s
  → verdict fits-but-slow. Asset on private release family-v1 (id 632969269); models.json mayaz-68m ready.
- 2026-10-12 13:30 K2 done (`mayaz-train-students`): calib-dev accuracy S32_in .7871, S32_cf .8027, S32_cf5 .8011
  (v1-32m .7905); soup kept S32_cf only (.8027). S17_v1 .7681, S17_cf .7654, S17_cf5 .7852.
  Selection (fixed rule): 32M — S32_cf / S32_cf5 / soup ineligible only because dbpedia14 drops 86/86 → 84/86
  (−2.3 pt vs tolerance 2.1 pt); S32_in also below v1. → by the rule v1-32m stays; holdout NOT opened for S32_cf
  (user decision pending). 17M — winner S17_cf5 (KD cross-fit, 5 epochs): calib-holdout .776 [.752, .798] vs
  S17_v1 .758 (+1.8 pt); raw ECE .150 (temperatures still to fit).
- 2026-10-12 13:45 User approved a selection-rule exception for S32_cf (dbpedia14 2-item miss treated as noise).
  Held-out once: S32_cf calib-holdout .7845 vs v1 .7854 (−0.1 pt; needs +1 pt) → not shipped. MayaZ-32M = v1-32m
  (frozen baseline). The calib-dev +1.2 pt was selection noise. Next: 17M (S17_cf5) freeze, export, K3b held-out.
- 2026-10-12 14:40 K3b (17M held-out, once): internal test .7807 (32M .7815), typed_decisions .7395 (32M .732),
  non-subjective eval .728 (32M .737); prompt_injections .699 vs .822 (9 of 73 items) is the weak spot. Report:
  doc/EVAL_REPORT_17m.md. 17M export: fp32 67.6 MB, INT8 55.4, embed8 18.7 (99.0% vs fp32, passes), embed4 13.9
  (95.0%, fails). Bench 512 MB / 10% CPU: fp32 p50 0.60 s, p95 2.2 s, peak 242 MB (served); embed8 p50 0.80 s,
  peak 176 MB (browser). Temperatures (fp32): holdout ECE all .033; 2 .043, 3-5 .054, 6-20 .065, 21+ .091.
  Web parity (Node WASM) passes for every released variant of all three tiers (|dp| <= 2.6e-6); 17M ~0.1 s/item.
  Registry: mayaz-17m ready (family-v1 asset 633129932). DEPLOY_REPORT and server/README rewritten for the family.
- 2026-10-12 15:10 Family release built (`scripts/package_release.py`, spec `doc/release/family.json`): release/
  mayaz-{17m,32m,68m}/ with model.safetensors + config.json, fp32 / INT8 [/ INT8+embed8] ONNX, tokenizer,
  temperatures, model card, MIT LICENSE, SHA256SUMS; licence/eval-set audit passes; every tier loads from its
  folder alone (torch and all ONNX variants agree on argmax). Zips uploading to the PRIVATE release family-v1.
  Public hosting (Hugging Face / public repo) and the live Render deploy still need the user's approval/credentials.

### Family status (2026-10-12)
| tier | backbone | held-out test | typed_decisions | served (Render free) | p50 / peak | browser |
|---|---|---|---|---|---|---|
| MayaZ-17M | ettin-17m, KD from 68M | .781 | .740 | fp32 67.6 MB | 0.60 s / 242 MB | embed8 18.7 MB, ~0.1 s |
| MayaZ-32M | ettin-32m, v1 | .782 | .732 | fp32 129.5 MB | 1.50 s / 353 MB | INT8 91.7 MB, ~0.5 s |
| MayaZ-68M | ettin-68m, v1 data | .813 | .764 | INT8+embed8 78.2 MB | 6.35 s / 367 MB | embed8 78.2 MB, ~1 s |
Open: typed_decisions 0.77 target missed by every tier (best 68M .764); per-bucket ECE > 0.05 in some buckets
for every tier; embed4 (4-bit embeddings) fails the 99% gate on all tiers; Render deploy (M4.6) needs credentials.

### 2026-10-13 · V2 diagnostics (branch v2-research; Self-run diagnose half, unofficial)
- E1–E3 v1 (2026-10-12) looped for 8 h with no output. The runner passed the tier folder as the release root,
  and the pool re-spawned the crashed workers. Fixed in cc606af: correct release root, a preflight forward pass,
  and workers that fail fast. 51d40ef added predictions streamed to disk, an 11 h stop and continuation kernels;
  the stop / resume was tested on Kaggle (113 + 87 = 200 items).
- Rerun on Kaggle CPU, all complete. Wall time: 17M 12 min, 32M 31 min, 68M 2 × 48 min. Every model has 22,966
  of 22,966 items scored and an identical 2% recheck; K5 found no gaps.
- Report `doc/V2_DIAGNOSTICS.md`, aggregates `doc/runs/v2diag_{summary,runs}.json`; roadmap L1–L8 in
  `doc/V2_ROADMAP.md`. The sealed halves are untouched and their sha256 values are recorded as the V2 acceptance contract.

### 2026-10-29 · V2 17M closeout (branch v2-research)
- 21 generations (g1-g21) on 17M. g21 (listwise loss) FAILED: calib-dev .7605, injection collapse on s6.
- Champion: clean-slate Opus / Sonnet / Haiku debate picked recipe g20-nodrop 3-0 (seed s5 2-1); the g20 greedy soup
  kept s7 alone, calib-holdout .7604 < .7637 tie, not used; targeted Fable audit picked s4 (injection .080 vs .165,
  capability tied); engineer crowned **g20-nodrop-s4**. Files: private Kaggle dataset `mayaz-v2-17m-champion`
  (sha256 in `research/v2-17m/champion.json`), tag `v2-17m-champion`.
- Against Laya (`doc/eval/V2_VS_LAYA.md`, fair option text after Fable VL-5): Laya leads capability (JevBench .584
  vs .407, Self-run on JevBench public items, unofficial; PAWS, pressure, yes/no, proxy); MayaZ leads structure and
  footprint (order flips 0% vs 27%, ood error .090 vs .326, wide_k .114 vs .271, calib-holdout +10.5 pt, 290 vs
  2,950 MB peak RSS, about 35x faster).
- calib-holdout is spent; sealed halves unopened; best.json (g10-m1) stays the 17M ratchet baseline.
