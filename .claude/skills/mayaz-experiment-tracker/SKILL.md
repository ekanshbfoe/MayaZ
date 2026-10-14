---
name: mayaz-experiment-tracker
description: Record every MayaZ experiment (training run, export, calibration, eval, diagnostic) in one ledger with config, code commit, data hash, metrics and verdict, optionally mirrored to a private Weights & Biases project. Use when starting or finishing any run, when comparing past runs, or when asked "what have we tried" or "which run produced X".
---

# MayaZ experiment tracker

## Source of truth: the ledger (in git)
`doc/runs/EXPERIMENTS.jsonl`, one JSON line per run, append-only (corrections are new lines with `"supersedes": "<id>"`):

```json
{"id": "2026-10-14-v2-o2-pairs-a", "date": "2026-10-14", "kind": "train|export|calib|eval|diag|data",
 "branch": "v2-research", "commit": "<git sha>", "tier": "mayaz-32m", "parent": "<run id or ckpt>",
 "data": {"name": "mayaz_v2", "sha256": "<of the train file list>"},
 "config": {"lr_encoder": 3e-5, "epochs": 3, "seed": 0, "token_budget": 16384},
 "where": "kaggle:<kernel slug> v<n>", "selection_split": "calib_dev",
 "metrics": {"calib_dev_acc": 0.0, "ece_max_bucket": 0.0},
 "artifacts": ["doc/runs/<name>.json"], "gate": "PASS|FAIL|n/a", "verdict": "one line", "label": null}
```
Rules: aggregates only (no item text, no per-item predictions); `label` carries the watermark when required ("Self-run diagnose half, unofficial", "Self-run on JevBench public items, unofficial"); pressure-set rows credit `gazelle93`; numbers from eval-only NC sets are marked `"private": true` and are never copied into public docs. The detailed metric JSON stays in `doc/runs/`, the ledger points at it.

## Workflow
1. **Before a run:** write the line with `gate` = the criteria you will apply (pre-registration) and `verdict` = "running".
2. **After:** append the completed line (metrics, gate result, verdict). Commit it with the run's other aggregate outputs — atomic commit, no co-author trailers.
3. **Query:** use `jq`/python over the ledger, e.g. best calib_dev per tier, all runs touching a data hash, all FAILs since a date. Answer "what have we tried" from the ledger plus `PROJECT_STATE.md`, not from memory.

## Optional W&B mirror
The W&B MCP server is configured (`claude mcp` entry `wandb`, needs `WANDB_API_KEY`). If the user wants it:
- Project `mayaz-lab`, entity = the user's, visibility **private**. Ask before creating it.
- Log only what the ledger holds (config + aggregate metrics + verdict). No datasets, no artifacts with item text, no protected-set numbers unless the user explicitly okays that W&B project for them.
- Kaggle training jobs may call `wandb.log` only if the key is passed as a Kaggle secret, never in code or staged datasets. Without a key, everything still works from the ledger.
