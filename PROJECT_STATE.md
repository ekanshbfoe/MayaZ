# MayaZ — project state
Updated: 2026-10-11 · Phase: P0 · Next: M1.0

Blueprint: approved 2026-10-11 (Master Blueprint v1). User cleared P0 and P1.

## Locked decisions (change only with user approval)
- Backbone `jhu-clsp/ettin-encoder-32m`; parallel option layout; reserved `<OPT>`/`</OPT>` boundary tokens;
  explicit position-id window mask; 1-layer masked head; boundary pointer/bilinear readout; final LayerNorm
- v1 = one question per forward pass; single-model tournament above ~20 options (no separate shortlister)
- Fallback to `ettin-encoder-68m` only if 32m misses 0.77 on typed-decisions test
- Loss: soft cross-entropy only (no RL); temperatures per (type × bucket {2,3–5,6–20,21+}), clamp [0.5, 5.0],
  fitted on the served (INT8 ONNX) logits
- Data: $0 plan — public datasets + open-weight teacher on Kaggle free GPU. No paid API calls.
- Learning-curve checks at 20k / 40k / 60k training steps; if accuracy is still climbing at 60k, pause and
  ask the user whether to generate more data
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
- [ ] M1.0 Eval harness + baseline table (Laya 0.766, Jev published numbers)
- [ ] M1.1 Item schema + validator, tests against fixtures first
- [ ] M1.2 Bucket matrix + dataset→decision renderers + label descriptions
- [ ] M1.3 Kaggle teacher-labelling notebook
- [ ] M1.4 Pilot (500 items), teacher/gold disagreement < 15%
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
- [ ] M3.4 Full run with eval at 20k / 40k / 60k steps
- [ ] M3.6 Eval report (position bias, buckets)
### P4 Export and deploy
- [ ] M4.1 ONNX fp32 export + parity
- [ ] M4.2 Weight-only INT8 + gate
- [ ] M3.5 Temperature fit on served logits (moved here)
- [ ] M4.3 Constrained benchmark + fp32/INT8 ship decision
- [ ] M4.4 FastAPI server
- [ ] M4.5 Constrained container gate
- [ ] M4.6 Render deploy (gate)

## Open questions for the user
## Decisions log
- 2026-10-11 Blueprint v1 approved; $0 data plan; MIT; private repo; 32m + single-model tournament.
## Run log (validation output, pasted)
- M0.2: `pytest -q` → 1 passed; `ruff check .` → All checks passed
