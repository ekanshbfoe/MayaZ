# Opus pre-dispatch audit: 32M Generation 3 (mix70k)

Date: 2026-11-01. Branch `v2-research` at a4ea170. Auditor: Opus (read-only; no GPU, no Kaggle, no edits outside this file).

## Verdict: CLEAR, with one step required before dispatch

The data file, the builder, the staged kernels and the training config do what the engineer asked for. They hold
exactly one change against g32-1-lr12e5: the training file. The judge can read the pre-registration, and the
pre-registration is coherent. No blocker is in the artifacts. One step must happen before the push (P3-1): commit the
four untracked `g32-3*.json` pre-registration files. If they are not committed first, the record cannot show
`amendment_before_gpu`.

All checks were run with `nice -n 15 env PYTHONPATH=src .venv/bin/python` (scripts in the session scratchpad,
streaming the JSONL files).

## Findings

### P3-1 (blocker for dispatch order; no artifact change): the pre-registration is not committed

- Evidence: `git status` shows `research/v2-32m/generations/g32-3.amend.json`, `g32-3.json`, `g32-3a.json` and
  `g32-3b.json` as untracked (`??`). `git log --diff-filter=A -1 -- …/g32-3.amend.json` returns nothing. The judge's
  `record_times` (scripts/v2_judge_generation.py:735-756) dates the amendment by that git query. Without a commit,
  `amendment_committed` is null, `amendment_before_gpu` and `amendment_before_results` are never set, and the
  pre-registration claim cannot be checked. Gen 2 committed its files in a54e6f4 at 18:04Z, before the first GPU
  sample at 19:38Z.
- Fix: commit the four files in one atomic commit before `kaggle kernels push`, with no Co-Authored-By trailer (memory
  rule). After that, do not modify them.

### P3-2 (verified): the 70k file is exactly the 100k file minus intent32 and yesno32

- `train_r10_mix100k.jsonl` (runs/cpujob_32_mix32_r9b/mix32/) sha `7d2a321d…` = the report's `derived_from`.
  `train_r11_mix70k.jsonl` sha `a8935de8…` = the report, the amendment `train_sha256` and both staged JOBs.
  `train_r9_nodrop.jsonl` sha `4c34387c…` = the report.
- Line counts: 98,388 → 70,388; r9 has 57,388. Split as raw byte lines, the 70k list equals the 100k lines with block
  not in {intent32, yesno32}, in the same order (`exact subset True`). All three files end in a newline.
- Block layout in the 100k file: r9 = lines 0-57,387. intent32 = lines 57,388-71,387 and yesno32 = 71,388-85,387, each
  one contiguous run of 14,000. paws32, adequacy32, ordinal32 and musique32 follow contiguously. Every other block
  count is unchanged (base 40,752, applies 1,000, noise 1,980, ood 2,000, injection 2,180, helpsteer2 1,800,
  wanli 2,000, needle 2,500, paws 3,176, paws32 4,000, adequacy32 2,000, ordinal32 4,000, musique32 3,000).
- The first 57,388 lines of the 70k file are byte-identical to `train_r9_nodrop.jsonl`. That covers every `target`
  (the 17M teacher soft targets: `label_source: teacher` 29,980) and every `meta.kd` record (48,631 lines).
  `meta.kd` is provenance only: the trainer reads `target`, `meta.weight`, `meta.gen` and `meta.cgroup`
  (src/mayaz/train/data.py:31-44), and `train/distil.py` already folded the soft targets into `target`.
  The dark knowledge is therefore kept bit for bit.
- The 70,388 ids are unique. The data dir holds a hardlink to the same file (inode 6557695, 2 links), and its report
  copy is identical to doc/runs/.

### P3-3 (verified): no hidden coupling to the dropped blocks

- cgroups (consistency / margin / contrast terms): no intent32 or yesno32 item has a `meta.cgroup`. No cgroup spans
  dropped and kept items. In the 70k file the PAWS minimal pairs are all intact: 3,588 `paws|` cgroups of size 2
  (r9 paws 1,588 + paws32 2,000). The global cgroup size histogram ({2: 6,420, 3: 143, 1: 175}) is necessarily the
  same as the 100k file's, because no dropped item has a cgroup.
- File-level statistics in the trainer: `la_tau` = 0 (not set by the recipe), so `template_priors` is not computed
  (`templates_with_prior` = 0, as in the baseline and Gen 2). `balance_yes` = False and `band_weight` = 0
  (`band_gate: gold` has no effect without a weight; same as baseline). No item carries `meta.weight` or `meta.gen`.
  No block weights exist and no label-balance pass runs. The batch plan (`plan_epoch`) uses only per-item lengths and
  cgroup units. Dropping blocks therefore changes nothing beyond which items are present, which is the intended single
  change.
- `group` (split key): 101 source groups had items in both a dropped block and a kept block (e.g. `boolq/train/791`,
  `banking77/train/1039`). That is harmless: group only matters for train/eval separation, and removing items cannot
  create leakage.
- The traced blocks (`paws`, `injection`, `applies`) are all still in the file.
- Note: the four shared template ids (`banking77|182dfb93a40a`, `boolq|noul`, `clinc150|773ce08ea11a`,
  `massive|982f9544a05c`) only matter for `la_tau`, which is 0.

### P3-4 (verified): contamination; nothing new can enter

- The file is a strict line subset of the scanned 100k file (P3-2), so the 100k scan bounds it from above. Per the scan
  (`doc/runs/scan_train_r10_mix100k.json`, 98,388 items, by-block counts match), the new blocks have 0 exact, 0
  segment and 0 near hits against all 11 protected sets: gate1, proxy_dev, v1/v2 calib_dev, v1_test (= holdout_32,
  per research/v2-32m/holdout_32.json), v1_eval, v1_calib_holdout, v1_calib, jevbench_public, proxy_dev_32 and
  yesno_dev. Every listed hit is r9's own, and those are unchanged from the baseline file.
- Independent spot check of the 70k file against holdout_32 (2,485), proxy_dev_32_A (738), proxy_dev_32_B (762) and
  calib_dev (1,315): 0 shared ids, 0 shared groups, 0 exact (state + question) matches.
- `check_trainable` passes with the 32M mandate and also with `allow=frozenset()`. No reserved source is present
  (2wiki, api_bank, docnli_squad, hwu64, rte, scitail, snips, squad, strategyqa, ultrafeedback, yelp).
- Note: the scan JSON records the Kaggle path and the item count but no sha. A `train_sha256` field in future scans
  would make the inheritance argument mechanical.

### P3-5 (verified): training config = g32-1-lr12e5 except for the file; the schedule is defined by epochs

- Each of the four candidates (g32-3.json = g32-3a.json + g32-3b.json, and the JOBs) matches g32-1-lr12e5-s0..s3
  (g32-1.json / g32-1c.json) and g32-2 on every key except `train_file`, `cid`, `recipe`/`arm` and `note`. The shared
  values are: `train` {lr_encoder 1.2e-4, epochs 6, consist .5, margin .5, contrast .5, contrast_margin 2.0,
  contrast_prefix "paws|", band_gate gold}, `render` {}, `head_seed` 0, seeds 0-3, and `trace` {paws, injection,
  applies, calib_dev}.
- The JOB matches Gen 2's on backbone `jhu-clsp/ettin-encoder-32m` @ `1b8ba064…`, export_chunk `128,1536`, tier
  mayaz-32m, by_recipe, best_id g32-1-lr12e5, pip pins, jevbench_sha `7625ecb1…`, proxy glob/prefix and serve 512
  positions (runner default `MAYAZ_MAX_POSITIONS=512`). `diff` of the staged run_v2gen.py files (3a vs 2a, and either
  vs kaggle/v2gen/run_v2gen.py) differs only on the JOB line, so the runner is the one Gen 2 used.
  No src/ or trainer change since a54e6f4 (git log --stat: only the builder, the merge tool and records).
- Schedule: `train()` builds the 6 epoch plans first, sets `total` = the sum of their steps, then derives
  `warm = 5 % of total` and a cosine decay over `total` (loop.py:109-118, 183-192). In-loop eval is off
  (`eval_every_samples` = 1e9). Steps therefore scale with the file: about 1.1k per epoch (6.6k per run) against
  9,216 per run in Gen 2 and about 5.4k for r9. That matches how Gen 1 and Gen 2 were run, and the 0.72x estimate in the
  amendment.
- 70,388 is under the 32M item cap of 100,000. Two candidates per kernel go to two trainers, one per T4. The 4 h
  watchdog leaves margin over the estimated 1.0-1.4 h.

### P3-6 (verified, note): dataset wiring

- `data/kaggle/v2_32m_data/` holds exactly `calib_dev.jsonl` (sha `594b6e1f…`, identical to the 17M calib_dev used by
  every baseline), `train_r11_mix70k.jsonl`, `report_train_r11_mix70k.json` and `dataset-metadata.json`
  (oceanhave/mayaz-v2-32m-data, private).
- The kernel locates the data dir by `one("**/report_train_r11_mix70k.json")`. The trainer then reads only
  `<data>/train_r11_mix70k.jsonl` and `<data>/calib_dev.jsonl`. `train.jsonl` is loaded only when a candidate has no
  `train_file`, and every candidate has one. Nothing needs the 100k file.
- No copy of the marker is in the code package (`find data/kaggle/v2_code -name 'report_train*'` returns nothing), so
  the glob cannot resolve into mayaz-v2-code. Because the marker name is new, a stale mount (the old version with the
  100k file) fails at start-up with "not found" instead of silently training on the wrong file.
- Both kernel-metadata files attach mayaz-v2-code, mayaz-v2-32m-data and mayaz-proxy-dev-32. The proxy glob
  `**/proxy/proxy_dev_32_A.jsonl` is unchanged from Gen 2.
- Note: per the stale-mount memory, publish the data version and wait until that version number shows Ready before
  pushing either kernel. The stager also rebuilt `data/kaggle/v2_code` (11:36). Its best/ (g32-1-lr12e5 seeds, anchor,
  noise floor) is the same as Gen 2's, and the new files are only the two tests and builder. Re-uploading it is
  optional but keeps provenance aligned. If you do, wait for Ready there too.

### P3-7 (verified): the judge can read the pre-registration

- `apply_amendment` reads only `targets`, `judge`, `contrast`, `seed_max_error`, `mean_regression`, `mean_max_delta`
  (and `prefer`). g32-3.amend.json carries `targets: []`, `judge: true`, `seed_max_error {injection .4}` and
  `mean_max_delta {injection .02}`, the same keys and values as g32-2.amend.json. The promotion rule (`promotion_2se`,
  k = 2, pooled SD) is in the judge code for tier ≠ 17M and is unchanged.
- `train_report("train_r11_mix70k.jsonl")` finds `data/mayaz_v2_32m/report_train_r11_mix70k.json`. Its `by_block`
  includes musique32, so `excluded_families` drops multi_hop_long for both sides, as pre-registered. Selection is the
  3-family score (intent / routing / ordinal).
- Baseline numbers checked against judged_g32-2 / ratchet_g32-2-mix100k and best.json: proxy A .6806 (seeds
  .7014/.6632/.6840/.6736), calib-dev .8005 (mean of .8091/.8030/.7966/.7932), injection .1458, paws .131, wide_k
  .1009, JevBench .4794, and the 4-family reference .5956 (mean of best.json proxy_dev_32.A). The amendment's
  `baseline` block is documentary; the judge recomputes everything from best.json.
- `selection_rule.injection_argmax`, `intent_massive` and `jevbench` are free text that no code reads, so the
  report-only argmax clause cannot act as a criterion. The judge does not compute argmax recall or SNIPS. They must be
  computed post hoc (Fable). The Gate 1 preds carry `probs` / `choice` per item, which is enough to do that.

### P3-8 (should-fix, wording only; can go into the P3-1 commit): make the partition first-match and complete

- (c) "ood > .13" and (d) "a Gate 1 floor other than ood fails" can both hold. Also, (b) does not say what happens if
  calib-dev or the JevBench anchor fails while every Gate 1 item passes. As written, such a run reads as (b), "the
  Gate-1-clean base".
- Fix (edit before committing, so it is still pre-registration): state "first matching clause decides, in order
  (a), (c), (d), (b), (e)". Add to (b): "and the calib_dev and G2 anchor criteria pass". Define "ood error mean" as the
  4-seed recipe mean of Gate 1 slice `ood` error (`gate1_summary_b.ood.error`; baseline .1056, g32-2 .1494).
  Optionally give `wide_k` a number: baseline .1009, g32-2 .0667, expected about .08-.10.

### P3-9 (note): merge tool is correct for the by-recipe judge; one timing gap remains

- Replay on Gen 2's real outputs (merge of runs/v2gen_g32-2a + 2b into the scratchpad, `diff -rq` against the
  hand-merged runs/v2gen_g32-2): every per-candidate file (gate1/, jevbench/, proxy/, yesno/, gen/cands/) is
  identical, and `gen/generation.json` is equal (s0-s3 in order). The only differences are added `_b` bookkeeping
  files and `gpu_util.csv` (the hand merge concatenated both kernels' CSVs; the tool keeps a's and writes b's to
  `gpu_util_b.csv`). The tool refuses repeated cids and conflicting per-candidate files.
  `tests/eval/test_merge_gen_kernels.py` and `tests/data/test_build_mix70k.py` pass (5 tests).
- Gap: the judge reads only `gpu_util.csv` for `first_gpu_use`, so `amendment_before_gpu` covers kernel a only. With
  P3-1 done well before both pushes this cannot change the outcome. Fix (later, optional): either push 3a first, or
  have `record_times` take the minimum over `gpu_util*.csv`.
- The in-kernel `recipe_ratchets` makes an empty `ratchet/` dir (targets `[]`), so no `ratchet/mix70k.json` can
  conflict between kernels. The judge runs the ratchet locally, as in Gen 2.

### P3-10 (note, record accuracy): `releasable_reason` is wrong for the 70k file

- The 70k file holds no ANLI, MNLI or MTOP item. Those sources were only in yesno32 and intent32. Sources in the file:
  helpsteer2, paws, banking77, typed_decisions, clinc150, massive, go_emotions, dbpedia14, snli, cfpb,
  amazon_reviews, musique, aegis, boolq, jailbreak, wanli, prompt_injections. `check_trainable(allow=∅)` passes. The
  report's and the amendment's "inherits ANLI / MNLI under the 32M mandate, MTOP" is therefore untrue. It does not
  affect training.
- Fix: in the amendment (before commit), say instead "releasable: false kept conservatively (V2 stays private); the
  file holds no mandate-only source". Correct the builder's hard-coded reason at the next rebuild. V2 never goes
  public, so the flag has no consequence.

### P3-11 (note): builder reproducibility

- `build_mix70k.py --mix` defaults to `data/kaggle/v2_32m_data/train_r10_mix100k.jsonl`, which no longer exists. A
  rerun with defaults fails (it fails loudly, not silently). The builder also records the input sha without asserting
  `7d2a321d…`.
- Fix (later): default to `runs/cpujob_32_mix32_r9b/mix32/train_r10_mix100k.jsonl`, and refuse a mix whose sha differs
  from the audited one unless a flag is given.

### P3-12 (note, interpretation): what Gen 3 can and cannot conclude

- Dropping both blocks at once is one change against the baseline (the file), which is correct for building a
  Gate-1-clean base. The result cannot say which block caused which Gate 1 failure (Fable's mapping: OOD ↔ intent32,
  CondaQA ↔ yesno32). A PASS of the floors confirms the joint attribution only.
- Against r9 the comparison is "+13k items of paws32 / adequacy32 / ordinal32 / musique32". The predicted outcome is
  no promotion, so a (b) outcome is the expected success. It is not an improvement claim.

## Checklist summary

| # | Item | Result |
|---|------|--------|
| 1 | 70k = 100k minus intent32/yesno32, byte-identical, order kept, r9 + soft targets intact, ids unique, sha agreement | PASS |
| 2 | Hidden coupling (cgroups, PAWS pairs, priors, balance, weights, kd) | PASS (none) |
| 3 | Contamination / reserved sources | PASS (strict subset of a clean scan; spot check 0) |
| 4 | Recipe identical to g32-1-lr12e5 except file; epoch-defined schedule | PASS |
| 5 | Kaggle data/code/proxy wiring; no need for the 100k file | PASS (wait for Ready) |
| 6 | Pre-registration judge-readable, baselines, rule unchanged | PASS; P3-1 commit required, P3-8 wording |
| 7 | Merge tool | PASS (P3-9 timing note) |
| 8 | Other waste risks | none found |
