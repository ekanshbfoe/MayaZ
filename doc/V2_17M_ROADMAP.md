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

- Run a T4 smoke test.
- Check agreement on PAWS-Wiki dev and BoolQ validation. **Gate:** PAWS agreement ≥ 0.9, otherwise Kev stays off all yes/no items.
- Label at τ = 1, on the judgement pool and HelpSteer2 only:
  - noul items in both option orders, dropping items whose answer flips;
  - a gold anchor kept, with margin ≥ 0.3.
- Long-state items get a privileged full-state target at weight 0.5.
- Check the Kev data card for JevBench exposure, and disclose it.

## Generations (2 recipes × 4 seeds each, judged on recipe means)

- **Gen A: stability and soup feasibility.**
  - The M1 recipe vs M1 + EMA + LLRD + in-batch balance + gold-gated band penalty, with a shared `head_seed`.
  - **Gate:** yes/no failure rate at or below the baseline's; calib-dev within its floor; interpolation barrier < 1 pt at α = 0.5. If the barrier test fails, souping falls back to EMA.
- **Gen B: data reallocation.**
  - The new 50k mix with a gold-only judgement pool vs the same mix with Kev τ = 1 on the judgement pool.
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
