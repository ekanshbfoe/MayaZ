---
name: mayaz-autonomous-loop
description: Run MayaZ work as a self-paced autonomous loop (the user starts it with /loop) — pick the next milestone or job step, act, verify, log, schedule the next wake-up, and stop at approval gates or on repeated failure. Use when the user asks to keep working unattended, run overnight, babysit Kaggle jobs, or "continue until done".
---

# MayaZ autonomous agent loop

## Each iteration
1. **Orient (cheap):** read `PROJECT_STATE.md` (Next / Open questions), `git status`, `git log -3 --oneline`, and the state of any running Kaggle session (`mcp__kaggle__get_notebook_session_status`).
2. **Choose one step:** the first open milestone whose dependencies are done (`maya-orchestrator` rules), or the next action of a running job (`mayaz-job-monitor`), or the next inner-loop generation (`mayaz-autoresearch`).
3. **Act** using the matching skill (TDD for code, eval gate for comparisons, etc.).
4. **Verify:** paste the real validation output into `PROJECT_STATE.md`'s run log. No output, no tick.
5. **Record:** atomic commit on the working branch (`v2-research` for V2; never `main` of the lab, never `public_export/`), no co-author trailers; a ledger line (`mayaz-experiment-tracker`).
6. **Pace:** `ScheduleWakeup` matched to what you wait for — a Kaggle job: about its expected runtime (e.g. 900–1800 s), idle with nothing pending: 1200–1800 s. Never poll every minute. Mark `noop: true` when nothing changed.

## Hard stops (end the iteration, write why in Open questions, notify the user)
- Any approval gate: paid spend, GPU run > 3 h or weekly GPU past 20 h, anything public (GitHub, HF, Kaggle visibility, Render), changing a locked decision, deleting data/checkpoints.
- The same failure twice after two different fixes.
- A gate FAIL that would require changing the gate.
- Anything that needs protected data (sealed halves, pressure set, NC sets) for something other than its allowed aggregate use.
- CPU temperature ≥ 70 °C or memory pressure on the local box: pause local work; Kaggle work may continue.
- The goal the user gave is met — stop the loop (`ScheduleWakeup` with `stop: true`) and summarise.

## Reporting
Each wake-up that did something ends with ≤ 5 lines: what was done, the evidence, what's next, when the next check is. A long quiet hold stays quiet. Never claim a job finished before its status says so.
