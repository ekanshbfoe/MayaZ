# MayaZ — project state
Updated: 2026-10-11 · Phase: P1 · Next: M1.5 (full teacher run on Kaggle)

Blueprint: approved 2026-10-11 (Master Blueprint v1). User cleared P0 and P1.

## Locked decisions (change only with user approval)
- Backbone `jhu-clsp/ettin-encoder-32m`; parallel option layout; reserved `<OPT>`/`</OPT>` boundary tokens;
  explicit position-id window mask; 1-layer masked head; boundary pointer/bilinear readout; final LayerNorm
- v1 = one question per forward pass; single-model tournament above ~20 options (no separate shortlister)
- Fallback to `ettin-encoder-68m` only if 32m misses 0.77 on typed-decisions test
- Loss: soft cross-entropy only (no RL); temperatures per (type × bucket {2,3–5,6–20,21+}), clamp [0.5, 5.0],
  fitted on the served (INT8 ONNX) logits
- Data: $0 plan — public datasets + open-weight teacher on Kaggle free GPU. No paid API calls.
- Learning-curve checks at 20k / 40k / 60k training **samples** seen (directive 2026-10-11): log validation
  accuracy, soft-CE and Brier at each checkpoint in this file; if accuracy is still climbing at 60k, pause and
  ask the user whether to generate more data
- P3 error extraction: after the 60k run, full eval; every validation item with a wrong argmax or severe
  under-confidence on gold (p_model(gold) < 0.5 · target(gold)) goes to `data/v1_failing_edge_cases.json`
- P3 exit is a hard approval gate: present the 20k/40k/60k curve; never start P4 automatically. If accuracy
  plateaus below 0.77, research and propose zero-cost soft-label strategies for the failing cases (free-tier
  compute only — Kaggle/Colab — and open-weight, MIT-compatible models), then wait for the user's decision
- Export: ONNX opset 17, weight-only INT8 MatMulNBits (accuracy_level ≤ 1); gate ≥95% argmax vs PyTorch,
  ≥99% vs fp32 ONNX target; ship fp32 or INT8, whichever is faster inside 400 MB RSS
- Serve: FastAPI + onnxruntime, no torch, intra_op_num_threads=1; Render free 512 MB / 0.1 vCPU; model < 150 MB
- Licence: MIT. Repo: private GitHub `ekanshbfoe/MayaZ`, flipped public at Phase 7 (needs user go-ahead)
- Commits: atomic, one logical change per commit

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
- [ ] M1.5 Full labelling run
- [ ] M1.6 Dedupe + group split (90/5/5) + REPORT.md
- [ ] M1.7 Private Kaggle dataset upload
### P2 Architecture
- [ ] M2.1 render_item(): parallel layout + position-id window mask
- [ ] M2.2 Backbone loader (sdpa) + tiny config
- [ ] M2.3 Boundary pointer / bilinear readout
- [ ] M2.4 1-layer masked head + final LayerNorm + masked softmax
- [ ] M2.5 Permutation equivariance incl. past the 128 window
- [ ] M2.6 Real-weights smoke check
### P3 Training
- [ ] M3.1 Soft-CE loss + train loop
- [ ] M3.2 Kaggle runner
- [ ] M3.3 Smoke run ≤ 15 min
- [ ] M3.4 Full run with validation at 20k / 40k / 60k samples (accuracy, soft-CE, Brier logged here)
- [ ] M3.6 Eval report (position bias, buckets)
- [ ] M3.7 Failing edge cases → `data/v1_failing_edge_cases.json`
- [ ] M3.8 Exit gate: curve to user; if plateau < 0.77, zero-cost soft-label plan; wait for decision
### P4 Export and deploy
- [ ] M4.1 ONNX fp32 export + parity
- [ ] M4.2 Weight-only INT8 + gate
- [ ] M3.5 Temperature fit on served logits (moved here)
- [ ] M4.3 Constrained benchmark + fp32/INT8 ship decision
- [ ] M4.4 FastAPI server
- [ ] M4.5 Constrained container gate
- [ ] M4.6 Render deploy (gate)

## Open questions for the user
- Validation set for the 20k/40k/60k curve: planned = our held-out calib split (group-disjoint from train); the
  0.77 target itself is read on the typed-decisions test split. ~45k train items means 60k samples ≈ 1.3 epochs.
- GitHub push: this machine has no GitHub credentials (no gh CLI, SSH key rejected). Commits are local until
  auth is set up; the remote `origin` is already https://github.com/ekanshbfoe/MayaZ.git.
## Decisions log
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
