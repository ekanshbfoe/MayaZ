# MayaZ V2 17M champion vs Laya (evaluation only, 2026-10-29)

Self-run evaluation, unofficial. JevBench numbers: "Self-run on JevBench public items, unofficial". The pressure set
is gazelle93's decision-models-under-pressure; only aggregates are reported, credited to gazelle93. ContractNLI,
pressure, and the other eval-only sets are private: these numbers must not appear in any public release (Phase 7).
Record: `doc/runs/v2_vs_laya.json` (aggregates only): the corrected Kaggle report output plus four hand-entered blocks (`jevbench_public_231`, `efficiency`, `parity`, `fairness_fix`) computed locally from the run files. Sealed halves were not opened. No training.

## Contestants
- **V2 champion: g20-nodrop-s5.** Crowned by an Opus / Sonnet / Haiku debate held on a clean slate (engineer
  request 2026-10-29): g20-nodrop unanimous, seed s5 by 2-1.
- **Shadow: g20-nodrop-s4**, Opus's vote.
- Both are 17M, fp32 ONNX, served through `app.inference.Model` on one ONNX thread.
- **Laya:** `convaiinnovations/laya`, Apache-2.0, 421M parameters.
  - Run with laya 0.3.3, the version behind its published .584, at revision 7b928d8, whose `model.safetensors` is identical to the 2026-09-19 checkpoint.
  - It goes through its own `predict` API; scripts/laya_predict.py does the item mapping.
  - **Fair option text (Fable VL-5, engineer decision 2026-10-29).** An option with no description reaches Laya in the same English words MayaZ renders (`humanize_label`), e.g. "card arrival" instead of `card_arrival`. Every item with such an option was re-scored on T4 x2 (kernel `mayaz-v2laya-gpu-bare`), and the report replaced Laya's earlier rows for exactly those items. That was 10,792 items: pressure 5,844, fast-decisions 1,289, wide_k 1,054, noise 1,015, order 750, ood 664 and needle 176. All numbers below are from the corrected run. JevBench is unaffected, because it runs through JevBench's own adapter with its own option text.
  - Accuracy ran on 2 sessions of T4 x2 (fp16, as the package runs on Turing). JevBench and latency ran on CPU.

**Parity checks:**
- Laya's self-run JevBench matches its published per-item results on 231/231 items.
- The champion's proxy and yes/no scores equal the stored g20 scores exactly.
- Its Gate 1 errors equal the g20 ratchet's per-seed readings.

## Results: Laya vs the champion (deltas are s5 − Laya)
Accuracy deltas come with a 95% group-bootstrap CI and the exact McNemar p. Gate 1 deltas are on error, where a negative number means MayaZ is better.

**Neutral ground** (not MayaZ-built). MayaZ trained on different splits of two of these sources: the PAWS row is PAWS-Wiki labeled_final *test* while r9 holds 3,176 labeled_final *train* items, and prompt-injections is deepset *test* while r9 holds 2,180 deepset *train* items. Laya's training data is undisclosed, so neutrality on its side is assumed throughout.

| Set | n | Laya | g20-s5 | g20-s4 | Δ s5 | p |
|---|---|---|---|---|---|---|
| JevBench public-231 | 231 | **.584** | .420 | .407 | −16.5 | 1e-4 |
| PAWS diagnose half | 3,979 | **.902** | .813 | .808 | −8.9 [−10.4, −7.6] | 3e-37 |
| fast-decisions | 2,407 | **.606** | .501 | .484 | −10.5 [−12.9, −8.0] | 1e-17 |
| pressure (gazelle93) | 5,844 | **.644** | .556 | .583 | −8.8 [−12.1, −5.9] | 6e-32 |
| ContractNLI (private) | 1,037 | .450 | .412 | **.475** | −3.9 [−8.4, +0.4] | .04 |
| CondaQA diagnose half | 3,701 | **.442** | .422 | .389 | −2.0 [−4.7, +0.6] | .07 |
| prompt-injections | 98 | .684 | **.745** | .714 | +6.1 [−9.2, +20.4] | .4 |

- JevBench by file, Laya vs s5: original .694 / .444, easy .958 / .708, hard .351 / .279.
- With the English-word labels, Laya now answers every item except 487 of the 5,844 pressure items, down from 1,068 in the first run. The shorter labels fit its 192-token head budget, which also clears all 94 wide_k overflows. The 487 are scored as **wrong**, not at chance; chance credit would add well under +1 pt to Laya's pressure score, so the direction is conservative against Laya. Every other set has 0 unanswered items.

**MayaZ-built Gate 1 suites (error):**

| Slice | Laya | g20-s5 | g20-s4 | Δ s5 [95% CI] |
|---|---|---|---|---|
| wide_k (up to 128 options) | .271 | **.130** | .114 | −14.1 [−19.6, −8.3] |
| order (permutation flips) | .270 | **.000** | .000 | −27.0 [−32.1, −22.2] |
| ood ("none of these") | .326 | **.086** | .090 | −24.0 [−28.5, −19.9] |
| applies | .185 | **.113** | .127 | −7.2 [−9.7, −5.1] |
| needle (long context) | .629 | **.554** | .521 | −7.5 [−15.2, +0.4] |
| CondaQA | .585 | .542 | .606 | −4.3 [−9.5, +0.5] |
| noise | .152 | .134 | .142 | −1.8 [−4.8, +1.3] |
| PAWS | **.123** | .160 | .174 | +3.7 [+1.7, +5.7] |
| injection | **.012** | .165 | .080 | +15.3 [+7.1, +23.1] |

**Home turf** (the MayaZ training distribution):

| Set | Laya | g20-s5 | Δ s5 |
|---|---|---|---|
| calib-holdout (one-time use) | .658 | **.764** | +10.5 [+6.9, +14.2], p 1e-10 |
| yes/no dev (balanced accuracy) | **.698** | .647 | accuracy −11.4 [−14.6, −8.2] |
| proxy dev (selection / all families) | **.647 / .608** | .621 / .536 | accuracy −9.8 [−12.6, −7.1] |

**Calibration:**
- As shipped (corrected run), g20-s5 has the lower ECE on 4 of 9 sets (fast-decisions, pressure, prompt-injections, calib-holdout) and Laya on 5 (CondaQA, ContractNLI, PAWS, yes/no, proxy). g20-s4 also has 4 of 9. Neither model is better calibrated overall.
- Laya's refit on calib-dev hits the 5.0 clamp on the global, choice|6-20 and choice|21+ keys. The other keys land at choice|2 1.14, choice|3-5 1.17, score 1.70 and noul 3.70. The refit helps Laya on 5 of the 6 diagnose sets and on calib-holdout and proxy. It hurts the two noul-only sets: PAWS .027 → .172 and yes/no .018 → .169.
- MayaZ's refit temperature is about 1.0, which confirms its shipped temperatures.

**Efficiency (1 CPU core):**

| | g20-s5 | Laya |
|---|---|---|
| Parameters | 17M | 421M (25×) |
| Peak RSS | 322 MB (s5's own JevBench C run; s4 290 MB) | 2,950 MB at 1 thread (9.2×) |
| Latency p50 / p95 | 26 / 357 ms (JevBench items, 1 thread) | 0.94 / 4.23 s on the same JevBench items at 4 threads (36× at p50; first item, a 56.6 s warm-up, excluded); 1.53 / 5.04 s at 1 thread on a 161-item calib-holdout shard |
| Fits Render free (512 MB, 0.1 vCPU) | yes | no |

## Reading
1. **Capability: Laya is the stronger model.** It wins JevBench by 16.5 pt, and the V2 victory condition (≥ .584) is not met. It also clearly wins 3 of the 6 neutral diagnose sets (PAWS, fast-decisions, pressure), the yes/no and proxy dev sets, and Gate 1 PAWS and injection. CondaQA, ContractNLI and prompt-injections are not clearly separated. MayaZ's one clear home-turf win, calib-holdout +10.5, is on its own training distribution.
2. **Structure: MayaZ is stronger by a wide margin.**
   - It is exactly permutation-invariant (0% order flips against Laya's 27%).
   - It picks "none of these" on out-of-distribution input (ood error .086 vs .326).
   - It scales to 128 options (wide_k error .130 vs .271). With fair option text, Laya's wide_k error falls from .429 to .271, so half of the earlier gap was the option text, not the model. The rest is real.
   - It is better on applies and long-context needle.
3. **Deployment: only MayaZ fits the target box.** With about 9× less memory and 36× lower median latency on the same items (MayaZ on 1 thread, Laya on 4), it is the only model of the two that runs on Render free.
4. **Champion vs shadow:** the two seeds tie overall.
   - s4 is better on injection (.080 vs .165), ContractNLI and pressure.
   - s5 is better on CondaQA, JevBench (+1.3) and fast-decisions.
   - The seed split stays open. Both seeds tie on calib-holdout at .7637 (934/1223), and calib-holdout is now spent. It was scored for s5, s4 and Laya, plus once more for a 161-item Laya latency shard. Any later seed or soup choice that cites calib-holdout is selection on the holdout, so it needs a recorded decision first (Phase 6 step 7).

## Caveats
- **Fixed:** the first run sent options with no description to Laya as raw snake_case keys. The corrected run gives both models the same English words on every affected item. Effect on Laya: wide_k error −15.8 pt, ood −4.6, order −1.0, pressure accuracy +2.6, fast-decisions −0.6, needle and noise unchanged. No conclusion flips. The first run's report is kept locally in `runs/v2laya/report_v1/`.
- The JevBench McNemar test is item-level, with no group CI. The yes/no balanced accuracy is pooled, not the series' per-family score.
- Laya 0.3.3 has no tournament or shortlist mode, which newer releases add (`doc/BASELINES.md`: Banking77 .425 → .610 with tournament). The wide_k and pressure results understate what the current Laya package can do.
- The Gate 1 suites are built from MayaZ's own sources (PAWS validation, CondaQA dev, V1 calib-dev). calib-holdout, proxy dev and yes/no dev follow MayaZ's training distribution and label templates.
- Laya ran in fp16 on the T4s for the accuracy sweep. JevBench ran in CPU fp32 and reproduces the published per-item results.
