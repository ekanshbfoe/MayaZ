---
name: mayaz-autoresearch
description: Karpathy-style autoresearch loop for MayaZ — the agent edits one training-recipe surface, runs fixed-budget experiments on Kaggle, scores them with an immutable evaluator on calib-dev, keeps improvements as commits and reverts the rest, within a user-approved GPU budget. Use when the user wants autonomous recipe/architecture search for a V2 objective (O1 long context, O2 yes/no, L4–L7) or asks for "autoresearch" / "the Karpathy loop".
---

# MayaZ autoresearch (inner loop)

Pattern from Karpathy's `autoresearch`: the human writes `program.md`, the agent edits one sandbox file, a fixed evaluator scores every run on a fixed budget, improvements are committed, failures reverted, repeat. Adapted here: compute is Kaggle (nothing heavy locally), runs are batched per kernel, and the budget and stop rules are explicit.

## Setup (once per research campaign; ask the user to approve the envelope)
Create on a branch `ar/<tag>` cut from `v2-research`:
```
research/<tag>/program.md     # human-owned: objective, metric, baseline, allowed surface, budget, ideas, rules
research/<tag>/recipe.py      # the ONLY file the agent edits (training config + hooks consumed by scripts/train.py)
research/<tag>/results.tsv    # one row per experiment: id, commit, metric, cost_min, status, note
```
`program.md` must state:
- **Objective + metric** (lower or higher better), e.g. calib-dev NLL, or noul balanced accuracy on the O3 dev split for O2.
- **Baseline** value measured by running the unchanged recipe ≥ 2 seeds; the **noise floor** = their spread. Keep a change only if it beats the best by more than max(noise floor, a fixed epsilon written in program.md).
- **Fixed budget per experiment** (tier 17M by default, a fixed number of samples or minutes, same for every run) so results are comparable.
- **Envelope:** total GPU hours for the campaign (counts against the 30 h/week Kaggle quota; > 3 h total or weekly use past 20 h needs the user's approval), max experiments, end date.

## Immutable (never edited in the loop)
The evaluator (`scripts/score_predictions.py`, `mayaz.eval.metrics`), the data files and splits, `mayaz.data.schema`, the render (`mayaz.model.render`) unless the campaign is explicitly about the render, and every test. A run that edits them is invalid. Selection uses `calib_dev` (or the O3 dev split) **only**; `calib_holdout` is opened once at the end for the single best recipe; sealed halves, diagnose halves and the pressure set are never used.

## The loop
1. Read `program.md`, `results.tsv` (what's been tried, what worked) and `git log` of the branch.
2. Propose a **generation** of K changes (K = what fits one kernel within the per-kernel budget, typically 3–6), each a small diff to `recipe.py` with a one-line hypothesis. Avoid repeating something already in `results.tsv`.
3. Stage them as one Kaggle job (the `scripts/run_experiments.py` pattern: several configs in one kernel, each with preflight + fixed budget, writing calib-dev predictions). Launch, then follow `mayaz-job-monitor`.
4. Score each with the immutable evaluator, then Gate 1 → Gate 2 (JevBench) → ratchet against M_{N-1} (`scripts/ratchet.py`, criteria in `mayaz-eval-gate`).
   - **PASS:** commit the recipe change (`ar: <hypothesis> (<metric> a→b)`, no co-author trailers); it becomes M_N.
   - **FAIL (non-destructive, `doc/rules/v2.md` §5):** commit the candidate state as `FAIL: <criterion and number>` (e.g. `FAIL: RAM 430 MB`), move its weights, logs and config to `runs/failed_experiments/model_<id>_<UTC timestamp>/` (gitignored), then restore the best recipe with a **new commit** (`git checkout <best> -- research/<tag>/recipe.py`). Never `git reset --hard`, never delete work.
   - Crashes are FAILs with the error noted.
   - **Step 0, always:** every candidate trains from a fresh `jhu-clsp/ettin-encoder-<tier>` backbone with a new head. Never initialise from a MayaZ checkpoint, never fine-tune over a failure.
5. Append rows to `results.tsv` and a ledger line per generation (`mayaz-experiment-tracker`).
6. **Discovery step** (`PLAN.md`, Dynamic Failure Discovery & Anti-Plateau Protocol): mine the current best model's errors (aggregates only), cluster by type × template × K × length × source × noise × confidence; a new cluster clearly above average error becomes a diagnostic slice F9, F10, … in `research/<tag>/FAILURE_MODES.md`, joins Gate 1, and gets a Step-0 fix hypothesis.
7. Continue with the next generation without asking. After 3 generations in a row without a PASS, start the anti-plateau protocol: hard-negative error slices into the mixture, structural knobs (segment embeddings, shared-state mask, margin penalties, listwise loss, length curriculum), and the bilevel outer loop (`mayaz-bilevel-autoresearch`) automatically.
8. **Only stop** when: GPU hours run out (pause, ask the user to connect another account), capacity saturation is proven across all authorised mechanisms (gains within the noise floor over ≥ 2 bilevel cycles, written up), or a human signs off. A plateau or fixing the 8 V1 failure modes is not a stop.

## Per-tier rules (`doc/rules/v2.md`)
- One tier at a time, 17M first; no training or evaluation of 32M/68M until the engineer approves 17M.
- Data caps: 17M ≤ 50,000 items, 32M ≤ 100,000, 68M ≤ 170,000.
- Diagnose each tier independently; a fix from one tier is a hypothesis on the next.

## End of campaign
Run `mayaz-eval-gate` on the best recipe at full scale (needs its own approval if > 3 h GPU), open calib_holdout once, write `research/<tag>/REPORT.md` (kept changes, discarded families, cost, final numbers, overfitting note: how many comparisons were made on calib-dev). Nothing is merged into `v2-research` or published without the user.
