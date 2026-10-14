---
name: mayaz-job-monitor
description: Launch, watch and summarise MayaZ Kaggle jobs (training, eval, diagnostics, export) — status polling, log tail summaries, failure triage, budget/continuation handling and output download. Use when a Kaggle kernel is running or just finished, when a job looks stuck, or when asked "how is the run going".
---

# MayaZ job monitor and log summariser

## Launch
Stage with the matching script (`scripts/kaggle_stage_train.py <mode>`, `kaggle_stage_v2diag.py`, `kaggle_stage_jevbench.py`, ...), then push with the Kaggle CLI or MCP (`mcp__kaggle__save_notebook`, `create_notebook_session`). Before any GPU job: `mcp__kaggle__get_accelerator_quota`; a GPU run > 3 h or one pushing weekly usage past 20 h needs user approval. V2 diagnostics are CPU-only. Every job must have a **preflight** (one forward pass / one step, `sys.exit(1)` on failure) and a **smoke** stage — this is the lesson from the 8 h E1–E3 loop (doubled model path + a Pool re-spawning a failing initializer).

## Watch (don't burn turns)
- Poll `mcp__kaggle__get_notebook_session_status` at a pace matched to the job (≈ every 10–20 min for multi-hour runs, not every minute). Use a background `Monitor`/until-loop rather than repeated foreground checks.
- Fetch logs with `mcp__kaggle__list_notebook_session_output` / `download_notebook_output`; save them under `runs/<job>/` (gitignored).

## Summarise a log (what to report, in this order)
1. State: running / complete / error / timed-out, wall time vs budget (`budget_s` 39600 for 11 h continuation jobs).
2. Progress: items or steps done / total, rate, ETA.
3. Health: preflight result; loss trend (step-10 vs latest; NaN/inf); validation metrics at each eval point; memory/OOM messages; repeated identical tracebacks (count them, show one).
4. Anomalies: the same error repeating, rate dropping to ~0, output files not growing, workers re-spawning.
5. Next action.
Keep the summary under ~15 lines; quote at most the last relevant traceback.

## Triage rules
- **Fail fast, don't loop:** if the same error repeats ≥ 3 times or progress stalls for 2 polls, cancel (`mcp__kaggle__cancel_notebook_session`) and report — after two different failed fixes, stop and ask.
- Path errors: check release root vs tier folder, dataset mount names (`/kaggle/input/<slug>`).
- Budget hit with `complete: false`: start a continuation kernel (`--continue <job>:<n>`, `--part`, `--done`) instead of rerunning; verify counts add up (e.g. 113 + 87 = 200) and rechecked items are identical.
- Never print item text from protected sets (pressure set, diagnose/sealed halves, NC eval sets) in a summary.

## Finish
Download outputs, aggregate with the job's script (e.g. `scripts/v2diag_aggregate.py`), log a ledger row (`mayaz-experiment-tracker`) and append the validation output to `PROJECT_STATE.md`'s run log.
