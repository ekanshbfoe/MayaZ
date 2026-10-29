# MayaZ V2 17M roadmap, rev. 2 (approved 2026-10-15)

- **Closed 2026-10-29** by engineer decision, victory rule not met; see "17M closeout and 32M amendment" at the end.
- **Mandate.** Stay on 17M until the final greedy soup reads **≥ 0.584 raw accuracy on JevBench public-231** (to beat Laya; 0.60 is the stretch target), or until every architectural fix is exhausted.
- **Victory rule.** One JevBench reading of the final soup ≥ 0.584, reported with the 4-seed mean and its 95% CI.
- This roadmap integrates the remediations in `doc/FABLE_SYSTEM_AUDIT_REPORT.md` (R-ids below). The 68M probe was rejected.

## Ground rules for every phase

**Step 0**
- Every run starts from a fresh, revision-pinned `ettin-encoder-17m` with a new head (R17).

**Judging**
- Recipes are judged on 4-seed means. Each yes/no slice also gets a failure-rate metric: the share of seeds that fail (R15).
- Finalists are judged soup vs soup. The baseline recipe is souped from its archived seeds (R7).
- JevBench is used only as a no-regression check, anchored to the best-ever soup (R16). It is never used for selection or tie-breaks.
- The temperature clamp [0.5, 5] stays unchanged. Underconfidence is fixed on the target and loss side only.

**Data**
- The cap is 50k. The V1 base keeps **≥ 35k** items (R12), with both option-count views of each row (F10).
- Licences are enforced in code (R14). ANLI is excluded. DocNLI is used only for SQuAD-origin rows.
- Human-gold blocks (PAWS, applies, injection) never get teacher labels.

**Speed**
- Seed-baseline judging runs inside the kernel, after a parity check.
- Downloads fetch judge outputs; weights download in the background.
- One trainer per GPU (R19).

**API**
- When K > 64 and the state is long, the state is truncated to 512 tokens instead of the request being rejected.

## Phase 0: CPU only, local

- **0.1 Hygiene**
  - Tokenizer cache bounded by bytes (R2).
  - Backbone revision pinned; torch/CUDA versions recorded (R17).
  - Licence allowlist enforced in the builder (R14).
  - Integrity check on archived weights.
- **0.2 Training code**
  - `head_seed` / `data_seed` split (R6).
  - EMA with step-scaled decay and bias correction (R18).
  - Layer-wise LR decay.
  - In-batch yes/no balance per template.
  - Band penalty gated on gold, not on the soft target (R9).
- **0.3 Judge and evaluator** (the diff is shown before any hash-lock update)
  - Recipe-mean judging.
  - Soup-vs-soup comparison.
  - Failure-rate metric with median/MAD floors.
  - Best-ever anchor.
  - In-kernel seed baseline.
- **0.4 Proxy dev set**
  - About 1,500 items in halves A and B, mirroring the JevBench families.
  - Built from permissively licensed validation/test splits, and contamination-checked.
  - Validated by scoring the archived checkpoints and the M1-recipe seeds.
  - **Gate:** Spearman ρ ≥ 0.6 against their JevBench readings.
  - *Decision note, 2026-10-16 (Fable Q11):*
    - The gate as run is **recipe-level split-half reliability ≥ 0.8** (option 1, `doc/runs/gate_0.4_r2.json`).
    - The selection score reads only intent, routing, ordinal and multi_hop_long (`mayaz.proxy.SELECTION_FAMILIES`).
    - The gate is still FAIL and provisional at 0.61.
- **0.5 ONNX microbenchmark** at L ∈ {512, 1,024, 1,536} × K ∈ {2, 20, 64}.
  - **Gate:** VmHWM < 360 MB at (1,536, 64).
  - Latency is measured at JevBench state lengths.
- **0.6 Select-then-read selector**
  - BM25 inside `render_item`, before `_fit`.
  - IDF computed within the document; deterministic tie-breaking; window fallback for JSON or code states.
  - `max_tokens` stays at 1,536.
- **0.7 Data**
  - MuSiQue train; SQuAD-origin DocNLI; WANLI train; HelpSteer2 adequacy.
  - Each source has a verified licence spec.
  - The selector's fire rate is reported.
- **0.8 Budget** (exactly 50,000)

  | Block | Items |
  |---|---|
  | V1 base | 35,000 |
  | PAWS | 2,500 |
  | Applies | 1,000 |
  | Injection (2 wordings) | 2,200 |
  | OOD | 1,500 |
  | Noise | 1,000 |
  | Judgement (WANLI 2,000 + HelpSteer2 1,800) | 3,800 |
  | Long-state (MuSiQue + SQuAD-origin DocNLI) | 3,000 |

- **0.9 Measurements**
  - Interpolation barrier between two archived seeds.
  - Post-hoc noul prior shift: fit on proxy A, test on proxy B. Expected gain ≤ +3 items (R20).

## Phase 1: Kev-4B teacher (alternate account, ≤ 3 GPU-h)

**Result, 2026-10-17: FAIL** (`doc/runs/phase1_kev_agreement.json`).
- PAWS agreement was 0.820 against the 0.90 gate. Kev's yes-rate was 0.635 on PAWS (gold 0.50) and 0.822 on HelpSteer2 (gold 0.50).
- There were no order flips, so the both-orders filter was inert.

**Engineer decision:** Kev-4B is halted as a yes/no source and replaced by **Phase 1b, the dual teacher** (below). The original Phase 1 spec stays here for the record.

- Run a T4 smoke test.
- Check agreement on PAWS-Wiki dev and BoolQ validation. **Gate:** PAWS agreement ≥ 0.9, otherwise Kev stays off all yes/no items.
- Label at τ = 1, on the judgement pool and HelpSteer2 only:
  - noul items in both option orders, dropping items whose answer flips;
  - a gold anchor kept, with margin ≥ 0.3.
- Long-state items get a privileged full-state target at weight 0.5.
- Check the Kev data card for JevBench exposure, and disclose it.

## Phase 1b: dual teacher (engineer decision 2026-10-17; one 2×T4 session, about 2–3 h)

**Teachers:**
- **DeBERTa-v3-large** (MIT):
  - 5-fold cross-fit by group on WANLI, base BoolQ and PAWS;
  - plus a decontaminated external pool (PAWS / WANLI / MNLI / BoolQ train, about 30k per fold; MNLI is teacher-training only);
  - temperature fitted on a 10% `cal` split per fold; out-of-fold logits only.
- **Qwen2.5-14B-Instruct-AWQ** (Apache-2.0):
  - scores HelpSteer2 and base BoolQ with a standard and a negated prompt, z = (z_std − z_neg) / 2;
  - a per-class bias and temperature are cross-fitted on gold, locally.

**Ensemble:** BoolQ averages the two teachers in logit space, with w fitted out-of-fold.

**Gates:**
- DeBERTa PAWS dev balanced accuracy ≥ 0.90, with |yes-rate − gold| ≤ 0.05.
- BoolQ yes-rate gap ≤ 0.05.
- Out-of-fold ECE ≤ 0.05, and out-of-fold balanced accuracy ≥ 0.695 (Kev + 0.05).
- A teacher that fails stays off its items.

**Result (full run 2026-10-17, 2 h 09 min on 2×T4; `doc/runs/phase1b_teachers.json`):**

| Teacher → task | Bal acc | ECE | Note |
|---|---|---|---|
| DeBERTa → PAWS suite | .947 | .017 | yes-rate .517 vs .500 |
| DeBERTa → WANLI | .713 | .047 | |
| DeBERTa + Qwen → BoolQ | .890 | .029 | w = 0.3–0.4 |
| Qwen → HelpSteer2 | .717 | .047 | yes-rate .603 vs .500 |

- The proposed bar was Kev + 0.10 (0.745). WANLI and HelpSteer2 missed it. The engineer lowered the bar to Kev + 0.05 on 2026-10-18, after seeing these numbers, so the gate is post hoc for those two tasks.
- All 5,952 relabel items now get teacher targets.

**Targets:**
- The gold anchor: α·onehot(gold) + (1 − α)·p_teacher, gold kept on top by a margin of 0.3.
- This is exactly α·CE(gold) + (1 − α)·CE(teacher) under soft-CE.

**Untouched:** PAWS stays teacher-eval only and gold-only in training. Every other block keeps its targets.

## Generations (2 recipes × 4 seeds each, judged on recipe means)

**Standing rules added 2026-10-19:**
- **Fable B6.** JevBench decides nothing. Not the kd-arm choice for g13, not any arm choice. Earlier commit messages that listed JevBench among kd's merits (7122d02, 01ed721) are superseded: that choice rests on the yes/no contrast and Gate 1 only. JevBench stays the no-regression anchor.
- **Engineer rule.** No dataset build or other heavy CPU job runs on the local machine. These go on Kaggle CPU kernels (`kaggle/cpujob`).
- **Scoreboard.** g10-m1 stays in `best.json` as the yardstick until a recipe passes. It is the 4-seed baseline that every later generation is judged against.

- **Gen A: stability and soup feasibility.**
  - The M1 recipe vs M1 + EMA + LLRD + in-batch balance + gold-gated band penalty, with a shared `head_seed`.
  - **Gate:** yes/no failure rate at or below the baseline's; calib-dev within its floor; interpolation barrier < 1 pt at α = 0.5. If the barrier test fails, souping falls back to EMA.
  - *Result, g10, 2026-10-18:*
    - **M1 promoted (g10-m1).**
    - **stab FAIL:** Gate 1 noise +1.9 pt, wide_k +1.9 pt.
    - The engineer read the barrier at α = 0.5: 0.71 pt below the chord, PASS (`doc/runs/barrier_g10_m1.json`).
    - Per Fable B7 the barrier is now the largest drop below the chord, with an item SE (`scripts/soup_v2.py`). The g10 reading has no SE: its 735 items give about 1.2 pt (Q14), so "not refuted" is the honest reading.
- **Gen B: data reallocation.**
  - ~~The new 50k mix with a gold-only judgement pool vs the same mix with Kev τ = 1 on the judgement pool.~~ (Kev failed Phase 1.)
  - Revised 2026-10-17:
    - **Arm 1, gold-only:** `train_r2`, with base BoolQ set to smoothed gold.
    - **Arm 2, dual-teacher KD:** `train_r3_kd`, the same items, with gold-anchor targets on WANLI, HelpSteer2 and base BoolQ.
  - **Gate:** wide-K and calib-dev within their floors; proxy-dev above its floor; noul balanced accuracy improves.
  - *What ran (dated notes, Fable B5). Every recipe was judged against g10-m1; none was promoted. The verdicts are in `research/v2-17m/judged_g1{1..4}.json`.*
    - **g11 (2026-10-18), three arms on `train_r2` / `r3`:**
      - The arms were gold, kd and perm (the S1 permuted control).
      - All three FAIL on CondaQA (+17–20 pt) and PAWS (+10–15 pt): the r2 mix cut PAWS 3,177 → 2,359 and shrank base BoolQ.
      - Proxy A rose about 8 pt, from MuSiQue alone (B10).
    - **g12, Gen B′ (2026-10-19):**
      - `train_r4_{gold,kd}`: h3 kept (PAWS 3,177), plus WANLI, HelpSteer2 and teacher BoolQ.
      - kd FAILs only on Gate 1 injection (+12.5 pt). gold FAILs more widely.
      - *Fable B3:* this gold arm is not a gold control. It replaces h3's V1-KD BoolQ targets with smoothed gold, so kd − gold partly measures soft vs hard BoolQ targets. Any future gold arm is "incumbent targets + new blocks smoothed gold". The teacher-knowledge test remains g11's kd − perm.
    - **g13, Gen B″ (2026-10-19):**
      - `train_r5_kd`: the two-wording injection block (2,180), with base paying 1,089 items.
      - Injection was fixed (.204), but noise, calib-dev and the anchor FAIL.
      - The pre-registered yes/no gain over g10-m1 was +2.5 pt, against a 2.9 pt floor (Fable B2 amendment).
    - **g14 (2026-10-19; the engineer overruled the 50k cap, 51,089 items):**
      - `train_r6_kd` = r4's full base + r5's injection block + KD targets.
      - The first generation to pass **every** no-regression check.
      - It FAILs only the yes/no gain: +1.1 pt against a 2.2 pt floor. The item CI is [−4.2, +6.4] and the MDE is 7.5 pt.
      - **The engineer carries this mix into Gen C.**
- **Gen C: select-then-read at 1,024 positions.**
  - Selector on vs off, both with the long-state block.
  - **Gate:** needle and long-state proxy slices improve; latency at JevBench lengths is within budget; RSS < 400 MB.
  - *Engineer decision, 2026-10-19:*
    - Gen C trains on g14's `train_r6_kd` (51,089 items, cap override), and **not** on a long-state block. Both arms render at `max_positions` 1,024, and the selector is the only difference.
    - So `multi_hop_long` is unseen in training, and the B10 rule (`v2_judge_generation.FAMILY_TRAIN_BLOCK`) keeps it in the selection score. If a MuSiQue block ever enters a mix, that family leaves the generation's selection score.
    - The yes/no dev set (about 1,500 items, `scripts/build_yesno_dev.py`, built on a Kaggle CPU kernel) replaces the 350-item proxy reading for any yes/no contrast.
    - Before Gen C, the pre-Gen-C audit items B3, B5, B6, B7, B10, B11, B12 and P25 are done in code or here.
  - **Result, g15 (2026-10-20):** both arms FAIL against g10-m1; nothing promoted.
    - Needle error .634 → .617 (sel_off) / .610 (sel_on), inside the seed floor. The selector makes no measurable difference.
    - sel_off regresses PAWS (+4.8 pt). sel_on regresses injection (+12.6 pt; one seed's recall fell to 24–46 %) and calib-dev (.761, threshold .762).
    - Peak VmHWM on the JevBench self-run: 637–693 MB (sel_off), 385–554 MB (sel_on), against 400 MB (g14: 336 MB).
    - Yes/no dev contrast, reported only: +5.4 / +4.8 pt over .584, item CI excludes 0; all of it from adequacy (+12.7 pt), fact flat.
  - *Engineer decision, 2026-10-20:*
    - The 1,024-position select-then-read architecture is dropped: too heavy for 17M and over the 400 MB budget. Later Gens render at 512 positions, as g14.
    - The g14 51.1k mix (`train_r6_kd`) stays the carried-forward data recipe. The yes/no gain is **consistent with, not validated as**, a gain of the mix (Fable C1, adopted by the engineer 2026-10-20): it was measured on the g15 arms (1,024 positions), all of it on in-distribution HelpSteer2-format adequacy items, and g14 itself has not been scored on the yes/no set. The mix is called validated only once g14's own four seeds clear g10-m1 on the yes/no set (Kaggle CPU `yesno_score` job).
    - **g14 scored (2026-10-20, `doc/runs/yesno_g14_post_hoc.json`):** g14's own four seeds at 512 positions read .633 against g10-m1's .584, **+4.9 pt, item CI [+2.3, +7.5]**, clearing the seed floor (1 pt) and the MDE (3.7 pt). The g15 arms add nothing over g14 (+0.5 / −0.1 pt, CIs include 0), so the gain is the mix, not the 1,024-position render. **The mix is validated on the yes/no dev set.** Scope: the gain is adequacy +10.6 pt (HelpSteer2-format, a block the mix trains on) and fact +1.0 pt (BoolQ, not significant), so it is an in-template gain, not yet a general yes/no gain.
    - The needle problem is attacked through data, not through memory expansion. g10-m1 stays the yardstick.
    - The Fable post-Gen-C audit comes before the next Gen is designed.
- **Gen D′ (g16, 2026-10-20; distinct from Gen D below): the data-side needle block.**
  - Spec: `train_r7_needle` = `train_r6_kd` byte-identical + 2,500 needle-in-filler views of base items, every needle inside the 512-position window by render check (53,589 items, engineer cap override); 512 positions head-only, plain M1, `head_seed` 0, seeds 0–3. Rule recorded before dispatch (`generations/g16.amend.json`): every no-regression criterion AND no seed above .40 injection error AND the locked needle target.
  - **Result: FAIL, nothing promoted.** The needle target clears (error .634 → .546, CI [−13.3, −4.3]; visible .434 → .663 against the ≥ .55 prediction, hidden flat .314 → .297). Four fails: seed s0 injection error .537 > .40; calib-dev .757 vs threshold .762; PAWS +3.0 pt; JevBench anchor .419 vs .437. RSS on the JevBench path 303.7 MB. Yes/no +3.0 pt (reported). 10th recipe judged against g10-m1.
  - *Fable post-g16 audit (`doc/audits/FABLE_AUDIT_G16.md`), adopted by the engineer 2026-10-22:*
    - The injection collapse is the trainer's: 8 of 48 seed runs since g10 exceed .40, across four seeds, so the per-seed rule fails a true-null 4-seed recipe about half the time (D1).
    - **The needle target is in-distribution for data-side recipes from g16 on** (D2): the suite's sources and filler are the block's, and nothing transferred (proxy `multi_hop_long`, extraction, JevBench items over 400 tokens all flat vs g14). The visible / hidden split stays as the leakage guard; transfer readings are reported next to it.
    - The block costs BoolQ about 2 pt (yes/no fact family and the proxy's BoolQ, D3); if it replicates in g17, the block is rebuilt from classification / NLI sources only.
    - calib-dev and PAWS are a standing debt of the g14 mix (about 1 pt and 3 pt vs g10-m1) plus one seed each; the pooled floor rewards a candidate's own seed spread, so the judge now reports the baseline-only floor next to it (D4).
    - The RSS criterion is the JevBench path (`rss_jevbench`); the deployed allocator still peaks 397–531 MB on the server replay, so the allocator policy is decided before Phase 6 and Phase 6 reads RSS on the replay path (D6).
    - Segment hits of the block (a shared line of ≥ 20 chars; exact and near duplicates are 0 against every set): Gate 1 0, proxy 21, V1 test 66, V1 eval 1, yes/no 31 — inherited from the base block's dbpedia14 / cfpb filler states, not new (D9).
- **Gen D″ (g17, engineer decision 2026-10-22): stability, data unchanged.**
  - Two recipes × seeds 4–7 on `train_r7_needle` byte-identical, g16's settings. Both hold out 10 % of the injection block's groups (218 probe items; 329 items out of training in all) and score that training-pool probe every epoch (recall at 95 % benign pass, balanced accuracy).
  - `replicate` ships the last epoch. `probe_ckpt` ships the last epoch unless probe recall fell more than 10 pt below its best epoch, then the best one. Seed replacement is rejected (selection on Gate 1); EMA alone is not the first remedy.
  - Judged against g10-m1 under g16's rule, unchanged; the replicate must clear the needle target on its own seeds. Predictions, the stop rule and the accepted confounds are in `generations/g17.amend.json`. 11th and 12th recipes against g10-m1.
  - **Result: FAIL, both recipes, nothing promoted.** Needle target clears in both (error .634 → .532 / .525; visible .677 / .680, hidden .310 / .321). No seed above .40 injection error (s7 .398 / .298). Fails: PAWS +4.5 / +6.3 pt; calib-dev .761 / .756 vs threshold .762; JevBench anchor (−1.6 pt, and 0.0 pt for `probe_ckpt`). Probe recall .90–.96 at every epoch of all 8 runs; the rollback never fired. Transfer flat. Yes/no +3.9 / +4.0 pt (reported).
  - *Fable post-g17 audit (`doc/audits/FABLE_AUDIT_G17.md`), adopted by the engineer 2026-10-22:*
    - The held-out probe measured nothing (at ceiling, the rollback could not fire, uncorrelated with Gate 1 injection; G17-1). **Arm 2 is abandoned**; the holdout did no measurable harm but no good either, and is dropped. A zero-holdout per-epoch training trace replaces it, recorded only.
    - The two arms were one recipe trained twice (G17-2): every arm difference is run noise.
    - calib-dev and PAWS misses are recipe-level on `train_r7_needle` (12 runs: calib-dev .758, PAWS .254), not seed wobble (G17-3); another r7 seed set would be a wasted attempt.
    - The JevBench anchor failed exact parity (CI half-width 3.2 pt at n = 231 > 3.0; G17-4). **Repaired:** the recipe mean may not sit more than 3.0 pt below the best-ever mean (point bound) and the item CI lower bound stays above −6.5 pt. g16 / g17 verdicts unchanged under it.
    - "Training fatigue" is not supported by the record (same schedule in all 14 recipes while PAWS moved with the data file) but was never tested: no run had a per-epoch PAWS reading (G17-5).
    - D3 (BoolQ cost of the block) did not replicate (G17-6): the block stands.
- **Gen E (g18, engineer decision 2026-10-22): the fatigue test.**
  - One recipe `epochs4` × seeds 4–7: g16's recipe on `train_r7_needle` byte-identical (no holdout) with epochs 6 → 4, everything else unchanged, plus the per-epoch training trace (training PAWS / injection / applies and calib-dev, recorded only).
  - Judged against g10-m1 under g16's rule with the repaired anchor. Predictions against the 12 r7 runs: fatigue → PAWS ≤ .234 and calib-dev ≥ .758; otherwise PAWS within floor, visible needle 3–5 pt lower, calib-dev 0.3–1 pt lower. Next step fixed now: PAWS unmoved → g19 paired PAWS block; calib-dev the only miss → no-drop mix. 13th recipe against g10-m1 (`generations/g18.amend.json`).
  - **Result: FAIL, nothing promoted; fatigue falsified.** PAWS error .254 → .324 (seeds .471 / .364 / .233 / .229; s4 over .40 fails stability), calib-dev .748, wide_k +2.1 pt, visible needle .604. Needle target clears (.560); repaired anchor PASS (−1.2 pt). The trace: training-PAWS near chance after epoch 1 (.51–.55) and still rising at epoch 4 (.79–.97); the seeds that fit it least fail Gate 1 PAWS most.
  - *Fable post-g18 audit (`doc/audits/FABLE_AUDIT_G18.md`), adopted 2026-10-24:* the outcome fell outside both pre-registered branches, so the "starving, not fatigue" reading and g19 are post hoc (G18-1); the trace supports under-training at 4 epochs on every fit-dependent slice but not the h3 → r7 PAWS debt at equal epochs, and Gate 1 PAWS sits 20–30 pt under training-PAWS in every seed (G18-2); for two-option items the existing pair hinge is a per-item margin with no cross-item term, and the first paired build skewed same-bag-of-words to 29 % (G18-3).
- **Gen F (g19, engineer decisions 2026-10-24): the paired PAWS block.**
  - `train_r8_pawspair` = `train_r7_needle` byte-identical except its PAWS block: 1,588 minimal pairs from PAWS-Wiki train (one paraphrase, one non-paraphrase of the same sentence 1), each gold half same-bag-of-words as in Gate 1's suite, no row overlapping any Gate 1 item (0 hits on every protected set, against r7's 122 Gate 1 near hits); built on Kaggle CPU.
  - Recipe `pawspair` × seeds 4–7, 6 epochs, plus the new pair contrast term on the PAWS pairs (weight .5, margin 2 nats) and the per-epoch trace. Three changes at once (contrast term, pair batching, re-sampled block); the 12 r7 runs are the control. A mechanism test, not expected to promote (calib-dev untouched). Predictions: PAWS ≤ .234 with every seed < .30, training-PAWS ≥ .98 by epoch 4, calib-dev .758 ± .005; refuted if training-PAWS ≥ .98 while Gate 1 PAWS ≥ .25. 14th recipe against g10-m1 (`generations/g19.amend.json`).
  - *Correction (Fable post-g19 G19-5a):* "byte-identical" holds after parsing, not on disk: 1,857 needle lines were re-serialised (JSON escaping only, `ensure_ascii=False`); the training data are identical. *Scan (D9):* the PAWS block has 0 exact / segment / near hits on every protected set; the needle block's segment hits (proxy 21, V1 test 66, V1 eval 1, yes/no 31; 0 with Gate 1) are inherited from the base block's dbpedia14 / cfpb filler states, as in r7 (`doc/runs/scan_train_r8_pawspair.json`).
  - **Result: FAIL, nothing promoted; PAWS cleared.** Gate 1 PAWS error .208 (g10-m1) → .154, CI [−6.7, −4.1] pt (seeds .163 / .160 / .148 / .147; the 12 r7 runs .254); both same-bag halves down (.195 → .148, .222 → .161). Training-PAWS ≥ .98 by epoch 4 in 3 of 4 seeds (s5 .977), .99+ at epoch 6; calib-dev .757 (as predicted). Fails: injection stability (s6 / s7 over .40, 2 collapses vs 1 allowed), CondaQA +3.2 pt over its 2.8 pt floor, calib-dev under .762. Needle target clears (.634 → .533); anchor PASS (+0.6 pt). Yes/no +4.1 pt (reported). Kernel GPU start 16:20:38 Z, after the amendment (15:00:49 Z); 52 min. 9 of 11 predictions held; missed: training-PAWS ≥ .90 after epoch 2 (s4 .891, s6 .856) and CondaQA within floor.
  - *Fable post-g19 audit (`doc/audits/FABLE_AUDIT_G19.md`), adopted 2026-10-25:* the PAWS gain is the paired, balanced, Gate-1-disjoint block with the pair terms, not the contrast term alone, which for two-option items only re-weights the per-item hinge (G19-1); the s6 / s7 injection collapses are the series' generalisation collapse (AUROC .88 / .81, rank lost on every wording including the seen one), not attributable to g19 and not cleared by it, and the training trace is blind to them by construction (G19-2); the next-step branches did not partition the outcome (G19-3); CondaQA is noise on g10-m1's best-of-16 draw, and the pooled injection floor (.179) was widened by the candidate's own collapses (baseline-only .058) (G19-4).
- **Gen G (g20, engineer decision 2026-10-25): the no-drop mix on r8.** Proposed by the post-g19 audit: `train_r9` = r8 plus the base items dropped at r4 (about 57.4k items), PAWS block and contrast term unchanged, 6 epochs, seeds 4–7, aimed at calib-dev ≥ .762. **Injection rule decided:** G1_stability (one collapse of four allowed) plus a recipe-mean regression test against the baseline-only floor; the absolute .40 per-seed rule (`G1_seed_max`, about 43 % false-fail on a true-null 4-seed recipe) no longer decides.
  - Built on Kaggle CPU: `train_r9_nodrop`, 57,388 items, sha 4c34387c; the 3,800 restored items split by source exactly as r4's manifest; r8's lines are r9's first 109,044,669 bytes (sha 6db2f630), so r8 is byte-identical on disk; 0 exact hits on every protected set, segment / near hits only on the base block at the h3 items' own rate (`doc/runs/scan_train_r9_nodrop.json`).
  - Recipe `nodrop` × seeds 4–7, everything else as g19. Predictions: calib-dev ≥ .762 (expected .767–.771); PAWS ≤ .17, every seed < .20; injection 0 of 4 over .40 expected (1–2 the lottery, 3–4 indicts the recipe); needle clears; refuted if calib-dev stays .757 ± .005. Next steps as an ordered partition: promote / replicate on seeds 8–11 if only injection or CondaQA fails / capacity (32M or 8 epochs) if calib-dev < .762 / read the PAWS fit if PAWS > .20 / otherwise read the failing slice. 15th recipe against g10-m1 (`generations/g20.amend.json`).
  - *Correction (Fable post-g20 G20-4f):* the restored items' near-hit rate is higher than the rest of the base block (5.3 % vs 3.9 % on Gate 1, 5.2 % vs 3.8 % on calib-dev), as hard-source V1 items are; 0 exact everywhere, the V1 base g10-m1 trained on. *Scan (D9), r7 / r8 / r9:* segment hits on proxy_dev (588) and the yes/no set (602) are almost all the HelpSteer2 block's shared item-template line, which the adequacy family also uses (Gen C C1); the rest are the base block's own V1 states and the needle block's embedded filler. Now also a `d9` field in the three data reports.
  - **Result: FAIL on calib-dev alone, nothing promoted; the no-drop lever is closed.** calib-dev .7607 (seeds .761 / .774 / .745 / .763) vs threshold .7620: the prediction (.767–.771) failed and the refuting pattern (.757 ± .005) holds; branch (c) fired. Everything else passes: injection 0 collapses, mean .109 vs .223 (−11.4 pt; G1_stability and G1_mean_regression PASS); PAWS .159; needle .634 → .540; CondaQA +3.3 pt, inside only the candidate-widened pooled floor; proxy A .643; JevBench .4351 (seeds .407 / .420 / .472 / .442), G2 and anchor PASS; RSS ≤ 322 MB. Amendment 20:10:06 Z, GPUs busy from 20:54:03 Z. 10 of 16 predictions held; missed: calib-dev ×3 (level, range, gain on choice / noul), the epoch-4 trace (2 of 4 seeds), yes/no fact within 1.5 pt of g19 (+2.1, the good direction) and adequacy within 3 pt (−3.1).
  - *Fable post-g20 audit (`doc/audits/FABLE_AUDIT_G20.md`), adopted 2026-10-25:* the 0.12 pt miss is inside g20's SE, but the r7 / r8 / r9 line (20 runs) is 1.37 pt under g10-m1 (t −4.3), on many-option choice, ordinal score and the proxy's routing family; dilution and the epoch budget are refuted by the trace (calib-dev peaks at epoch 4) (G20-1). Branch (c)'s two options are unsupported as written: 8 epochs is contradicted by the trace, 32M is outside this roadmap's 17M mandate and unmeasured for RSS at 512 positions (G20-2).
- **Gen H (g21, engineer decision 2026-10-25): the listwise loss on r9.** Roadmap item 2 (the loss part; per-K temperature stays with Phase 6's refit) on `train_r9_nodrop`, one change on top of g20, seeds 4–7, judged under g20's rule; aimed at the choice / score / routing debt, two-option items unchanged by construction. If its refuting pattern holds (calib-dev .758–.763 with choice and routing flat), g22 is a 32M capacity diagnostic, after a mandate amendment and an RSS bench at 512 positions. Spec, predictions and amendment committed before dispatch.
  - Settings (engineer decision 2026-10-25): top-3 ListMLE, a rank counts only with a target gap ≥ .05, weight .3; items with ≥ 3 options only (33,318 of r9's 57,388: 27,725 choice, 5,593 score). Predictions: calib-dev ≥ .762 (expected .765–.770), choice ≥ .825, score ≥ .54, proxy routing ≥ .71; two-option slices unchanged. Refuted if calib-dev .758–.763 with choice and routing flat. 16th recipe against g10-m1 (`generations/g21.amend.json`).
  - *Result (2026-10-25): FAIL, nothing promoted.* calib-dev .7605, inside the refuting band; injection collapse on s6 (error .322); ood +3.1 pt; routing +3.1 pt, within the proxy family's noise (G21-2). Fable post-g21 audit PASS (`doc/audits/FABLE_AUDIT_G21.md`); its advice against the partition's first match, branch (d), was followed.
- **Gen D: lr 2e-4 at matched optimiser steps**, using √batch scaling (R18). Skipped if Gen A still shows yes/no failures.
- **Gens E and later: exhaust the 17M architecture.**
  1. Segment embeddings + injection head.
  2. Listwise loss + per-K temperature.
  3. Shared-state attention mask.
  4. Length curriculum.
  5. Target sharpening.

## Phase 6: ship

1. Train 8 seeds with a shared `head_seed`.
2. Build the greedy soup, selecting on proxy A and reporting on proxy B (R5).
3. Refit temperatures on the soup's ONNX logits.
4. Run the soup-vs-soup ratchet.
5. Export, then check parity.
6. Bench RSS and latency.
7. Open calib-holdout once.
8. Read JevBench once, and report it with its CI and the seed mean.

## 17M closeout and 32M amendment (engineer decision 2026-10-29)

- **Outcome.** The victory rule was not met. No soup reached .584. The g20 greedy soup kept s7 alone and read .7604
  on calib-holdout, below the .7637 tie, so it was not used and not read on JevBench. The best single run,
  g20-nodrop-s4, reads .407 on JevBench public-231 (Self-run on JevBench public items, unofficial); Laya reads .584.
  The phase is closed by the engineer's decision rather than by either exit condition of the mandate.
- **Champion.** `g20-nodrop-s4`, crowned on the clean-slate debate (recipe 3-0), the soup check and the targeted
  Fable s4-vs-s5 audit (injection error .080 vs .165, capability tied). Record: `research/v2-17m/champion.json`.
  Evaluation: `doc/eval/V2_VS_LAYA.md`. Files backed up in the private Kaggle dataset `mayaz-v2-17m-champion`, with sha256
  sums in the record, and git tag `v2-17m-champion`.
- **Spent sets.** calib-holdout was read for s4, s5, Laya and the soup. It is not used for any further selection
  without a recorded decision. The sealed halves remain unopened.
- **Baselines.** `research/v2-17m/best.json` (g10-m1) stays the 17M recipe ratchet baseline. The 32M phase defines
  its own baseline in its plan.
- **Amendment: the next phase is 32M** (`jhu-clsp/ettin-encoder-32m`), replacing the 17M-only mandate and the
  rejection of a larger probe for this scope. Step 1 is the RSS and latency bench at 512 positions (G20-2) on a Kaggle CPU
  notebook, with no training. Before any GPU dispatch, a 32M plan with its spec, predictions and approval stops is
  written and approved. All ground rules above carry over: Kaggle-only compute, JevBench out of selection, the
  licence and eval-set rules, and the Render 512 MB / 0.1 vCPU envelope (peak RSS ≤ 400 MB).
