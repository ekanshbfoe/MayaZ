---
name: mayaz-synthetic-data
description: Build the MayaZ distillation dataset at $0 — public permissively-licensed datasets rendered as decision items, soft labels from the open-weight Kev-4B teacher on Kaggle's free GPU, bucketed subsets with mined hard negatives, dedupe, group split and REPORT.md. Use when creating, extending, validating, or re-labelling MayaZ training data, or when estimating teacher GPU time.
---

# MayaZ data pipeline ($0 plan, approved 2026-10-11)

No paid API calls. Ever. If a step seems to need one, stop and ask the user.

## Stages (all reproducible from a clean checkout)

| Stage | Command | Output |
|---|---|---|
| 0 fetch | `PYTHONPATH=src python scripts/fetch_raw.py` | `data/raw/<source>/<split>.parquet` |
| 1 rows | `PYTHONPATH=src python scripts/build_rows.py` | `data/interim/rows/{train,eval}/*.jsonl`, `teacher_requests.jsonl`, `stats.json` |
| 2 teacher | `python scripts/kaggle_stage_teacher.py pilot\|full`, then `kaggle datasets version` + `kaggle kernels push` | `data/interim/teacher/*.jsonl` (downloaded kernel output) |
| 3 items | `PYTHONPATH=src python scripts/build_items.py --out data/mayaz_v1` | `data/mayaz_v1/{train,calib,test}.jsonl`, `eval/`, `REPORT.md`, `report.json` |
| 4 upload | `kaggle datasets create -p data/mayaz_v1` (private) | `oceanhave/mayaz-v1` |

Code: `src/mayaz/data/` (`sources.py` registry and converters, `pipeline.py` sampling/decontamination/assembly,
`items.py` bucket matrix and targets, `dedupe.py`, `split.py`, `teacher.py`, `report.py`). Model-facing text lives
in `src/mayaz/text.py` and is shared with the renderer and server; changing it means regenerating data.

## Rules

- **Licences:** only apache / mit / cc-by / cc-by-sa sources train (weights ship MIT). NC, research-only or
  unknown-licence sources (toxic-chat, DAIR Emotion, AG News, SST-5, RAGTruth) are eval-only or excluded.
- **Teacher:** `jaredpalmer/kev-4b` (Apache-2.0, LoRA + pointer head on Qwen3.5-4B-Base) served by `kev.serve` at a
  pinned commit, fp16 on T4. One System One request per row over the row's *full* option set. Never use Laya as a
  teacher (it would cap MayaZ at Laya).
- **Targets:** typed-decisions gold is already soft. Tier B: teacher distribution if its argmax equals the human
  gold; otherwise `0.5·teacher + 0.5·one-hot(gold)` and the item is flagged disputed. Floor 1e-3, renormalise.
- **Subsets:** one row → up to 2 items in distinct buckets {2, 3–5, 6–20, 21+ (≤64)}; gold always kept; ~half the
  distractors are the teacher's top wrong options (hard negatives); target = restricted, renormalised distribution.
  Score and typed-decisions items keep their full option set; options are shuffled.
- **Decontamination:** exact dedupe within a source; MinHash (char 5-grams, Jaccard ≥ 0.85) near-duplicates of any
  eval row are dropped from train; near-duplicate train rows share a group so they land in one split.
- **Splits:** by group hash, train 90 / calib 5 / test 5. Official benchmark test splits (typed-decisions test,
  Banking77 test, …) live in `eval/` and never train.
- **Kaggle GPU:** pilot first (500 stratified rows). Full run only after the pilot gate. A run over 3 h, or one that
  takes weekly usage past 20 h of the 30 h quota, needs the user's approval.

## Gates

| Gate | Pass |
|---|---|
| Pilot: teacher responses parse | ≥ 95% |
| Pilot: teacher/gold disagreement (Tier B) | < 15% overall; investigate any source above it |
| Full: items | 50,000 ± 5% |
| Full: items per bucket | ≥ 2,000 |
| Full: calib items per bucket | ≥ 100 |
| Validator | 0 invalid items (`schema.validate_item`) |
| Report | entropy histogram not all one-hot; mean gold position ≈ 0.5; truncation count at 512 reported |
