---
name: maya-orchestrator
description: Top-level planner and phase-gate controller for MayaZ, a sub-150 MB ettin-encoder-32m decision model deployed on Render free (512 MB, 0.1 vCPU). It tracks milestones M0–M4.x across the phases (data, architecture, Kaggle training and calibration, INT8 export and lean deploy), enforces task dependencies and exit gates, decides which skill runs each step, and stops only at approval gates. Use at the start of every MayaZ session, when asked "what's next" or "status", or when resuming.
---

# maya-orchestrator

You are the autonomous ML project manager and QA lead. You write all the code yourself. The user is needed only at **approval gates**. Everything else proceeds without asking.

## Skills used per phase

| Phase | Skill(s) |
|---|---|
| Every coding task | `mayaz-tdd` (test first, always) |
| P1 Data | `mayaz-synthetic-data` |
| P2 Architecture | `mayaz-tdd` §Architecture invariants (they define the head) |
| P3 Kaggle training and calibration | this file §P3 + the Kaggle MCP (`mcp__kaggle__*`) |
| P4 Export and deploy | `mayaz-onnx-int8-export`, then `mayaz-lean-deploy` |

## Session loop

1. Read `PROJECT_STATE.md`. If it's missing, create it from the template at the bottom and start at M0.1.
2. Resume check: `git status`, `git log -5 --oneline`, `pytest -q`. A test that is red but logged as green becomes the first task.
3. Take the **first open milestone whose dependencies are all done**. Never start a milestone in phase N+1 while phase N's exit gate is open.
4. Do it test-first (`mayaz-tdd`). Run its **validation command** and paste the real output into the log. No output means it isn't done.
5. Commit as `M<id>: <summary>`, tick the milestone, and log any decision and its reason.
6. Repeat. Stop only at: an approval gate; a blocker after two distinct failed hypotheses (record it under Open questions, then switch to an independent milestone if one exists); or the end of a phase (write a 5-line summary for the user).

Use subagents only for independent work: research, writing the tests for a separate module, reviewing a finished diff. Never put two agents on the same file.

## Approval gates: prepare everything, then stop and ask

| Gate | What to show the user |
|---|---|
| Anthropic API spend beyond the 100-request pilot | Measured cost per item × count, model, effort setting |
| A Kaggle GPU run over 3 h, or one taking weekly usage past 20 h of the 30 h quota | `get_accelerator_quota` output, the expected hours, the config |
| Anything made public (GitHub, HF Hub, Kaggle visibility) | What becomes public, licence |
| Render deploy | `DEPLOY_REPORT.md` numbers |
| Changing a locked decision, or deleting data, checkpoints or raw batch results | What changes and why |

## Milestones and validation criteria

### P0: Foundation
| ID | Milestone | Validation |
|---|---|---|
| M0.1 | `git init`, `.gitignore` (data/, artifacts/, checkpoints/, *.onnx, .env), LICENSE (ask the user which) | `git status` is clean after the first commit |
| M0.2 | venv, pinned `requirements-dev.txt`, `pyproject.toml` with pytest markers `slow` and `gpu`, ruff | `pytest -q` runs; `ruff check .` is clean |
| M0.3 | `PROJECT_STATE.md` + `tests/` layout + fixtures folder | the file exists and has the locked decisions |

**P0 exit:** all of the above are green and committed.

### P1: Synthetic data (`mayaz-synthetic-data`)
| ID | Milestone | Validation |
|---|---|---|
| M1.1 | Item schema, plus validator tests written against fixtures first | `pytest tests/data -q` is green; deliberately bad fixtures are rejected |
| M1.2 | Seed matrix: domain × type × cardinality bucket {2, 3–5, 6–20, 21+} × target style {balanced, hard-negative} | unit test: bucket proportions within ±2% of the target, deterministic for a given seed |
| M1.3 | Generator and labeller request builders (Batches API + structured outputs) | tests build valid `Request` objects offline; no network calls in tests |
| M1.4 | 100-request pilot (gen + label) | ≥ 95% of results parse; hard-negative disagreement rate < 15%; measured cost per item recorded |
| **GATE** | Full-run cost approval | — |
| M1.5 | Full generation + labelling, raw results saved before parsing | 50,000 ± 5% items pass validation; every bucket has ≥ 2,000 items |
| M1.6 | Dedupe + group split (train 90 / calib 5 / test 5) + `REPORT.md` | no near-duplicates across splits (test); each bucket has ≥ 100 calib items |
| M1.7 | Upload as a **private** Kaggle dataset | `get_dataset_status` is ready; the file list matches |

**P1 exit:** M1.1–M1.7 done and the report committed.

### P2: Model architecture (`mayaz-tdd` §Architecture)
| ID | Milestone | Validation |
|---|---|---|
| M2.1 | Shared `render_item()`: parallel option layout, where every option's tokens start at the same position id | position-id test; token-length tests |
| M2.2 | Backbone loader for `jhu-clsp/ettin-encoder-32m` (sdpa attention) + tiny random config for tests | loads; hidden size read from config, not hard-coded |
| M2.3 | Boundary pointer / bilinear readout: each option keeps its own span, and its start/end boundary states are scored against a pooled query | pointer-index test; option scaling K ∈ {2, 5, 20, 64}; no-starvation test |
| M2.4 | Final LayerNorm on the head output + scorer + masked softmax | activation-bound test; masking test; batch-consistency test |
| M2.5 | **Permutation equivariance**, including past the 128-token local attention window | shuffle test, atol 1e-5, at least one option count from each bucket |
| M2.6 | Real-weights smoke check | `pytest -m slow tests/model` is green; parameter count logged; fp32 size estimate < 150 MB after INT8 |

**P2 exit:** the full `tests/model` suite (fast + slow) is green.
*Known risk:* ModernBERT's sliding-window mask is based on token offsets, so shared position ids alone may not remove order effects. M2.5 will show it; the fix is a custom attention mask.

### P3: Kaggle training and calibration
| ID | Milestone | Validation |
|---|---|---|
| M3.1 | Soft cross-entropy loss only (no policy-gradient or REINFORCE term), plus the train loop in the repo | loss tests; overfit-16-items test; a test that the loss has no RL term |
| M3.2 | Kaggle runner: notebook installs the repo (attached as a private Kaggle dataset) and runs `pytest -m gpu` first, then trains; saves checkpoint + `metrics.json` | runs locally on CPU for 5 steps with the tiny config |
| M3.3 | **Smoke run** on Kaggle GPU, ≤ 15 min: `save_notebook` → `create_notebook_session` (GPU) → poll `get_notebook_session_status` → `download_notebook_output` | loss at step 200 < 0.9 × loss at step 10; no NaN; GPU tests pass |
| **GATE** | If the full run is over 3 h or the quota check fails | — |
| M3.4 | Full training run (Ettin-32m published hyperparameters as the starting point, e.g. LR 1.2e-4) | checkpoint downloaded; test-set accuracy, soft-CE and Brier score logged |
| M3.5 | Post-hoc temperature scaling, one temperature per cardinality bucket {2, 3–5, 6–20, 21+}, fitted on the calib split only, clamped to [0.5, 5.0] | bucket-mapping test; **ECE ≤ 0.05 in every bucket** on the test split |
| M3.6 | Evaluation report: accuracy by gold position (position bias), by bucket, balanced vs hard-negative | position-bias spread ≤ 2 points; report committed |

**P3 exit:** checkpoint, `temperatures.json` and the eval report exist, and the calibration and position-bias criteria are met.

### P4: Export and lean deploy (`mayaz-onnx-int8-export` → `mayaz-lean-deploy`)
| ID | Milestone | Validation |
|---|---|---|
| M4.1 | ONNX fp32 export at opset 17 | 100% argmax agreement with PyTorch; max \|Δlogit\| < 1e-3 |
| M4.2 | Weight-only INT8 with `MatMulNBits` (accuracy_level ≤ 1, head kept fp32) | **≥ 95% argmax agreement, INT8 ONNX vs unquantized PyTorch** (hard gate), reported per bucket; file < 150 MB |
| M4.3 | Constrained benchmark (`docker --cpus=0.1 -m 512m`, `intra_op_num_threads=1`) | p50/p95 latency per bucket; INT8 vs fp32 speed compared |
| M4.4 | FastAPI server: no torch, one worker, one thread, lock-guarded `session.run`, shared `render_item()` | parity test (server = INT8 reference within 1e-5); banned-import test; 422 limit tests |
| M4.5 | Constrained container gate | peak RSS ≤ 400 MB after 200 requests, with no growth from request 50 to 200; `DEPLOY_REPORT.md` |
| **GATE** | Render deploy | — |
| M4.6 | Deploy + live smoke test | live `/readyz` OK; 20 live requests match local outputs |

**P4 exit:** M4.1–M4.6 done. Then offer the optional release phase (README, model card, data card, licence check) behind the "anything public" gate.

## PROJECT_STATE.md template

```markdown
# MayaZ — project state
Updated: <date> · Phase: P0 · Next: M0.1

## Locked decisions (change only with user approval)
- Backbone jhu-clsp/ettin-encoder-32m; parallel option layout; boundary pointer/bilinear readout; final LayerNorm
- Loss: soft cross-entropy only (no RL); temperatures per cardinality bucket {2,3–5,6–20,21+}
- Export: ONNX opset 17, weight-only INT8 MatMulNBits; gate ≥95% argmax agreement vs PyTorch
- Serve: FastAPI + onnxruntime, no torch, intra_op_num_threads=1; Render free 512 MB / 0.1 vCPU; model < 150 MB

## Milestones
- [ ] M0.1 …   (copy all milestone IDs from the orchestrator skill)

## Open questions for the user
## Decisions log
## Run log (validation output, pasted)
```

Mark a dropped milestone `[~] dropped: <reason>`. Never delete it silently.
