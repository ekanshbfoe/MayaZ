---
name: mayaz-parallel-agents
description: Split MayaZ work across parallel subagents or a multi-agent workflow safely — when to fan out, how to partition so no two agents touch the same file, worktree isolation, budget, and how to merge and verify results. Use when a task has several independent parts (reviewing many reports, writing tests for separate modules, staging several Kaggle jobs, researching options, running review dimensions in parallel).
---

# MayaZ agent workflows and parallelization

## When to fan out
Fan out only when the parts are **independent** (no shared file, no ordering dependency) and each part would cost real context to do inline. Do it yourself when the task is one file, one fact, or a sequence where step N needs step N-1's output.

Good fits: research questions; writing tests for separate modules; reviewing a diff along separate dimensions (correctness / leakage-and-licence / memory); summarising several Kaggle logs; drafting several independent docs. Bad fits: anything that edits the same file, anything touching `public_export/` publishing, anything that reads protected data.

## Tools, smallest first
1. **One `Agent` call** (`Explore` for read-only search, `general-purpose` for multi-step) — the default.
2. **Several `Agent` calls in one message** — they run concurrently. Each prompt must be self-contained: goal, exact files, what to return (a short structured result, not file dumps), and the rules below.
3. **`isolation: "worktree"`** for any agent that edits code, so parallel edits can't collide; merge its branch yourself after review.
4. **`Workflow`** (orchestrated pipelines) only when the user explicitly asks for a workflow / multi-agent orchestration in their own words; keep it under 10 agents unless they raise the limit, and state the rough cost first. Load the `workflow-authoring` skill before writing one.

## Partition rules
- One owner per file. Write the file→agent map before launching.
- Agents never commit or push, never publish, never change repo visibility, never call Kaggle/HF/GitHub write APIs, never start Kaggle jobs. The lead does all outward-facing and git actions after review (atomic commits, author `ekanshbfoe`, no co-author trailers).
- Data rules travel in every prompt: no reading or printing of sealed halves, diagnose-half items, the gazelle93 pressure set or eval-only NC sets (AG News, SST-5, DAIR Emotion, ContractNLI); aggregates only.
- Local box is ~3.7 GB RAM, i3: agents may run `pytest -q`, `ruff`, small scripts — no training, no full ONNX evals, no parallel heavy jobs. At most 2–3 agents running local commands at once; check CPU temperature and stop at ≥ 70 °C.

## Merge and verify
- Treat each agent's report as a claim: spot-check the key fact (open the file, rerun the test) before relying on it.
- Merge worktree branches one at a time; run `pytest -q` and `ruff check .` after each.
- Never present a pending agent's result as done; say it's still running.
