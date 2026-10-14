---
name: mayaz-dataset-validate
description: Build or extend a MayaZ item dataset and validate it before it is used — schema, licences, label sanity, bucket and type balance, group splits, contamination and a data report. Use when creating a new data version (v2 contrastive pairs, long-state items, junk/none items, noise augmentation, the O3 dev set), converting a new source, or before uploading a dataset to Kaggle.
---

# MayaZ dataset builder and validator

Building the V1 distillation data from scratch (raw fetch → teacher labels) is covered by `mayaz-synthetic-data`. This skill is the build-and-validate loop for any new data version.

## Pipeline (existing code)
| Stage | Command / code |
|---|---|
| raw → rows | `scripts/fetch_raw.py`, `scripts/build_rows.py` (`mayaz.data.sources` registry = licence gate) |
| rows + labels → items, split, report | `scripts/build_items.py --out data/<name> [--teacher ...] [--pilot]` |
| calib halves | `scripts/split_calib.py data/<name>` |
| V2 data | `scripts/gen_pairs.py` (minimal pairs), `scripts/clean_select.py`, `scripts/build_v2.py`, `scripts/stage_v2_data.py` |
| per-item schema | `mayaz.data.schema.validate_item(x) -> list[str]` (empty = valid) |

## Validation checklist (all must pass; paste the output into the run log)
1. **Schema:** `validate_item` returns no errors for every item; types ∈ {choice, noul, score}; 2–256 options, unique keys; noul keys `true`/`false`; score keys `"0".."n-1"`; soft labels sum to 1 ± 1e-6 and the gold key has the max or the item is flagged.
2. **Licence:** every `source` is in the registry with a licence allowed for training. Eval-only NC sets (AG News, SST-5, DAIR Emotion, ContractNLI), the gazelle93 pressure set, diagnose halves, sealed halves and JevBench items are **never** training sources. Use **train splits only** of PAWS / PAWS-X / CondaQA etc.
3. **Balance:** counts per type × bucket {2, 3–5, 6–20, 21+} × source; for noul the yes-rate per question template within 40–60% (O2/L1); score levels not all on one end.
4. **Length (O1):** histogram of rendered token length with the current render budget; share truncated.
5. **Splits:** groups disjoint across train/calib/test; calib_dev/calib_holdout disjoint; deterministic re-run gives identical files (compare sha256).
6. **Contamination:** run `mayaz-contamination-check`; zero exact matches with any eval/diagnose/sealed item.
7. **Spot check:** 30 random items per new source printed locally for a human look — only from licensed training data, never from protected sets.

## Outputs
- `data/<name>/` stays out of git (gitignored); commit only `doc/DATA_REPORT_<name>.md` with aggregates (counts, balance, lengths, dedupe and contamination numbers, licences).
- Kaggle upload: **private** dataset only (`kaggle datasets create|version -p ... -r zip`); verify the file list.
- Memory: this box has ~3.7 GB RAM — stream JSONL, don't load whole parquet sets; big builds run on Kaggle CPU.
