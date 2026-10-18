# MayaZ V2 17M roadmap, rev. 2 (approved 2026-10-15)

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

- **Gen A: stability and soup feasibility.**
  - The M1 recipe vs M1 + EMA + LLRD + in-batch balance + gold-gated band penalty, with a shared `head_seed`.
  - **Gate:** yes/no failure rate at or below the baseline's; calib-dev within its floor; interpolation barrier < 1 pt at α = 0.5. If the barrier test fails, souping falls back to EMA.
- **Gen B: data reallocation.**
  - ~~The new 50k mix with a gold-only judgement pool vs the same mix with Kev τ = 1 on the judgement pool.~~ (Kev failed Phase 1.)
  - Revised 2026-10-17:
    - **Arm 1, gold-only:** `train_r2`, with base BoolQ set to smoothed gold.
    - **Arm 2, dual-teacher KD:** `train_r3_kd`, the same items, with gold-anchor targets on WANLI, HelpSteer2 and base BoolQ.
  - **Gate:** wide-K and calib-dev within their floors; proxy-dev above its floor; noul balanced accuracy improves.
- **Gen C: select-then-read at 1,024 positions.**
  - Selector on vs off, both with the long-state block.
  - **Gate:** needle and long-state proxy slices improve; latency at JevBench lengths is within budget; RSS < 400 MB.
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
