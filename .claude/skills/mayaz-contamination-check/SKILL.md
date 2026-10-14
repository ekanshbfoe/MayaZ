---
name: mayaz-contamination-check
description: Check MayaZ training data for exact and near duplicates and for overlap with any evaluation, diagnose, sealed or benchmark item, before training or before reporting a benchmark number. Use when adding a data source, generating synthetic or contrastive pairs, building a dev set, or when a result looks suspiciously good.
---

# MayaZ contamination and dedup checker

## Tools that already exist (use them, do not rewrite)

| Need | Code |
|---|---|
| Normalisation, exact key | `mayaz.data.dedupe.normalize`, `exact_key(state, question)` |
| Near duplicates | `mayaz.data.dedupe.cluster_near_duplicates(texts, threshold=0.85)` (MinHash char 5-grams, 16×4 LSH, union-find) |
| Train vs eval removal + group merge | `mayaz.data.pipeline.remove_contaminated(train, evals, threshold=0.85)` → `{exact_dupes, contaminated, merged_groups}` |
| Benchmark overlap (word 5-grams) | `contamination()` in `scripts/jevbench_report.py` (pattern to copy for new benchmarks) |
| Group-level splits | `mayaz.data.split.assign_split / split_calib / assign_fold` (by `group`, deterministic) |
| Sealed halves | `mayaz.diag.split.half_of`, `assert_not_sealed(path)` |

## Procedure

1. **Within the new data:** exact dedupe on `exact_key`, then near-dup clusters at 0.85. Near-duplicates must share one `group` so they land in the same split (that is what `remove_contaminated` does).
2. **Against everything evaluated:** compare the candidate training texts (state, and question + option texts for generated items) against
   - `data/mayaz_v1/{calib,calib_dev,calib_holdout,test}.jsonl` and `data/mayaz_v1/eval/*.jsonl`,
   - the V2 dev set and its holdout (O3) once they exist,
   - every diagnose half **and** every sealed half — sealed halves are hashed against, never read for content by a human or printed; compute signatures in a script and output counts only,
   - the gazelle93 pressure set and JevBench public items (counts only).
   Drop any training row that is an exact or near (≥ 0.85) match; for benchmarks also run word-5-gram overlap and flag items with any shared 5-gram above a 0.5 ratio.
3. **Generated / paraphrased data** (`scripts/gen_pairs.py`, augmentation): also check the *source* item of each pair. A pair whose seed came from an eval split is contaminated even if the text was edited.
4. **Split leakage:** assert no `group` appears in more than one of train / calib / test; assert calib_dev ∩ calib_holdout groups = ∅.

## Report

Write aggregates only (counts per source and per eval set, thresholds, salt, code commit) to `doc/runs/contamination_<name>.json` and a short table in the reply. **Never print or commit item text** from eval-only NC sets, the pressure set, diagnose or sealed halves. Gate: 0 exact matches with any eval/sealed item; near matches removed, counts reported. If the count is non-zero after removal, stop and report rather than lowering the threshold.
