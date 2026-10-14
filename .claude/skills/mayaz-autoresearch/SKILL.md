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
4. Score each with the immutable evaluator. For each: improvement beyond the threshold → commit the recipe change (`ar: <hypothesis> (<metric> a→b)`, no co-author trailers); otherwise discard (it stays only as a `results.tsv` row). Crashes count as discards with the error noted.
5. Append rows to `results.tsv` and a ledger line per generation (`mayaz-experiment-tracker`).
6. Continue with the next generation without asking — **within the envelope**. Stop when the envelope or the max experiments is spent, the quota check fails, 3 generations in a row bring no keep (report a plateau), or an approval gate is hit.

## End of campaign
Run `mayaz-eval-gate` on the best recipe at full scale (needs its own approval if > 3 h GPU), open calib_holdout once, write `research/<tag>/REPORT.md` (kept changes, discarded families, cost, final numbers, overfitting note: how many comparisons were made on calib-dev). Nothing is merged into `v2-research` or published without the user.
