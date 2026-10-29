# MayaZ V2 17M champion vs Laya (evaluation only, 2026-10-29)

Self-run evaluation, unofficial. JevBench numbers: "Self-run on JevBench public items, unofficial". The pressure set
is gazelle93's decision-models-under-pressure; only aggregates are reported, credited to gazelle93. ContractNLI,
pressure, and the other eval-only sets are private: these numbers must not appear in any public release (Phase 7).
Record: `doc/runs/v2_vs_laya.json` (aggregates only): the corrected Kaggle report output plus four hand-entered blocks (`jevbench_public_231`, `efficiency`, `parity`, `fairness_fix`) computed locally from the run files. Sealed halves were not opened. No training.

## Contestants
- **V2 17M champion: g20-nodrop-s4** (crowned by the engineer 2026-10-29, on the targeted Fable s4-vs-s5 audit).
  - The recipe g20-nodrop was chosen unanimously by an Opus / Sonnet / Haiku clean-slate debate. Its 2-1 seed vote for s5 leaned on calib-dev, a number s5 was picked on.
  - The audit found injection the only gap above noise: s4 .080 vs s5 .165, ~51 of 600 items, ~4.5 SE. Of the four g20 seeds, s5 is the worst there and s4 the second-best.
  - Capability ties on every set not used for selection: calib-holdout 934 = 934, JevBench 94 vs 97 of 231, yes/no, proxy and the remaining Gate 1 slices all within noise. s4 also peaks at 290 vs 322 MB.
  - The g20 greedy soup kept s7 alone and read .7604 on calib-holdout (930/1223), below the tie, so nothing was taken from it.
- **Runner-up: g20-nodrop-s5.** Better on negation (CondaQA, Gate 1 .542 vs .606, diagnose .422 vs .389).
- Both are 17M, fp32 ONNX, served through `app.inference.Model` on one ONNX thread.
- **Laya:** `convaiinnovations/laya`, Apache-2.0, 421M parameters.
  - Run with laya 0.3.3, the version behind its published .584, at revision 7b928d8, whose `model.safetensors` is identical to the 2026-09-19 checkpoint.
  - It goes through its own `predict` API; scripts/laya_predict.py does the item mapping.
  - **Fair option text (Fable VL-5, engineer decision 2026-10-29).** An option with no description reaches Laya in the same English words MayaZ renders (`humanize_label`), e.g. "card arrival" instead of `card_arrival`. Every item with such an option was re-scored on T4 x2 (kernel `mayaz-v2laya-gpu-bare`), and the report replaced Laya's earlier rows for exactly those items. That was 10,792 items: pressure 5,844, fast-decisions 1,289, wide_k 1,054, noise 1,015, order 750, ood 664 and needle 176. All numbers below are from the corrected run. JevBench is unaffected, because it runs through JevBench's own adapter with its own option text.
  - Accuracy ran on 2 sessions of T4 x2 (fp16, as the package runs on Turing). JevBench and latency ran on CPU.

**Parity checks:**
- Laya's self-run JevBench matches its published per-item results on 231/231 items.
- Both seeds' proxy and yes/no scores equal the stored g20 scores exactly.
- Their Gate 1 errors equal the g20 ratchet's per-seed readings.

## Results: Laya vs the champion (deltas are s4 − Laya)
Accuracy deltas come with a 95% group-bootstrap CI and the exact McNemar p. Gate 1 deltas are on error, where a negative number means MayaZ is better.

**Neutral ground** (not MayaZ-built). MayaZ trained on different splits of two of these sources: the PAWS row is PAWS-Wiki labeled_final *test* while r9 holds 3,176 labeled_final *train* items, and prompt-injections is deepset *test* while r9 holds 2,180 deepset *train* items. Laya's training data is undisclosed, so neutrality on its side is assumed throughout.

| Set | n | Laya | g20-s4 (champion) | g20-s5 | Δ s4 | p |
|---|---|---|---|---|---|---|
| JevBench public-231 | 231 | **.584** | .407 | .420 | −17.7 | 3e-5 |
| PAWS diagnose half | 3,979 | **.902** | .808 | .813 | −9.3 [−10.7, −8.0] | 1e-40 |
| fast-decisions | 2,407 | **.606** | .484 | .501 | −12.3 [−14.6, −9.8] | 2e-23 |
| pressure (gazelle93) | 5,844 | **.644** | .583 | .556 | −6.1 [−9.2, −3.1] | 2e-16 |
| ContractNLI (private) | 1,037 | .450 | **.475** | .412 | +2.5 [−2.4, +7.5] | .2 |
| CondaQA diagnose half | 3,701 | **.442** | .389 | .422 | −5.3 [−8.1, −2.6] | 2e-6 |
| prompt-injections | 98 | .684 | .714 | **.745** | +3.1 [−8.2, +14.3] | .7 |

- JevBench by file, Laya vs s4: original .694 / .417, easy .958 / .729, hard .351 / .261.
- With the English-word labels, Laya now answers every item except 487 of the 5,844 pressure items, down from 1,068 in the first run. The shorter labels fit its 192-token head budget, which also clears all 94 wide_k overflows. The 487 are scored as **wrong**, not at chance; chance credit would add well under +1 pt to Laya's pressure score, so the direction is conservative against Laya. Every other set has 0 unanswered items.

**MayaZ-built Gate 1 suites (error):**

| Slice | Laya | g20-s4 (champion) | g20-s5 | Δ s4 [95% CI] |
|---|---|---|---|---|
| wide_k (up to 128 options) | .271 | **.114** | .130 | −15.7 [−21.2, −10.0] |
| order (permutation flips) | .270 | **.000** | .000 | −27.0 [−32.1, −22.2] |
| ood ("none of these") | .326 | **.090** | .086 | −23.6 [−28.3, −19.9] |
| applies | .185 | **.127** | .113 | −5.8 [−8.3, −3.6] |
| needle (long context) | .629 | **.521** | .554 | −10.8 [−18.3, −2.9] |
| CondaQA | .585 | .606 | .542 | +2.1 [−3.0, +7.1] |
| noise | .152 | .142 | .134 | −1.1 [−4.1, +2.2] |
| PAWS | **.123** | .174 | .160 | +5.1 [+3.0, +7.3] |
| injection | **.012** | .080 | .165 | +6.8 [+3.4, +11.3] |

**Home turf** (the MayaZ training distribution):

| Set | Laya | g20-s4 (champion) | Δ s4 |
|---|---|---|---|
| calib-holdout (one-time use) | .658 | **.764** | +10.5 [+6.7, +14.1], p 1e-10 |
| yes/no dev (balanced accuracy) | **.698** | .626 | accuracy −12.7 [−15.8, −9.7] |
| proxy dev (selection / all families) | **.647 / .608** | .629 / .546 | accuracy −9.4 [−12.2, −6.8] |

**Calibration:**
- As shipped (corrected run), g20-s4 has the lower ECE on 4 of 9 sets and Laya on 5. g20-s5 also has 4 of 9 (fast-decisions, pressure, prompt-injections, calib-holdout). Neither model is better calibrated overall.
- Laya's refit on calib-dev hits the 5.0 clamp on the global, choice|6-20 and choice|21+ keys. The other keys land at choice|2 1.14, choice|3-5 1.17, score 1.70 and noul 3.70. The refit helps Laya on 5 of the 6 diagnose sets and on calib-holdout and proxy. It hurts the two noul-only sets: PAWS .027 → .172 and yes/no .018 → .169.
- MayaZ's refit temperature is about 1.0, which confirms its shipped temperatures.

**Efficiency (1 CPU core):**

| | g20-s4 (champion) | Laya |
|---|---|---|
| Parameters | 17M | 421M (25×) |
| Peak RSS | 290 MB (s4's own JevBench C run; s5 322 MB) | 2,950 MB at 1 thread (10.2×) |
| Latency p50 / p95 | 27 / 354 ms (JevBench items, 1 thread) | 0.94 / 4.23 s on the same JevBench items at 4 threads (35× at p50; first item, a 56.6 s warm-up, excluded); 1.53 / 5.04 s at 1 thread on a 161-item calib-holdout shard |
| Fits Render free (512 MB, 0.1 vCPU) | yes | no |

## Reading
1. **Capability: Laya is the stronger model.** It wins JevBench by 17.7 pt over the champion, and the V2 victory condition (≥ .584) is not met. It also clearly wins 3 of the 6 neutral diagnose sets (PAWS, fast-decisions, pressure) plus CondaQA against s4, the yes/no and proxy dev sets, and Gate 1 PAWS and injection. ContractNLI and prompt-injections are not clearly separated. MayaZ's one clear home-turf win, calib-holdout +10.5, is on its own training distribution.
2. **Structure: MayaZ is stronger by a wide margin.**
   - It is exactly permutation-invariant (0% order flips against Laya's 27%).
   - It picks "none of these" on out-of-distribution input (ood error .090 vs .326).
   - It scales to 128 options (wide_k error .114 vs .271). With fair option text, Laya's wide_k error falls from .429 to .271, so half of the earlier gap was the option text, not the model. The rest is real.
   - It is better on applies and long-context needle.
3. **Deployment: only MayaZ fits the target box.** With about 10× less memory and 35× lower median latency on the same items (MayaZ on 1 thread, Laya on 4), it is the only model of the two that runs on Render free.
4. **Champion (s4) vs runner-up (s5):** they tie on capability, so safety decided.
   - s4 has half s5's injection error (.080 vs .165, ~4.5 SE) and is better on ContractNLI and pressure (~3 SE each).
   - s5 is better on CondaQA (~3 SE). JevBench (+1.3) and fast-decisions are within noise.
   - calib-holdout is now spent. It was scored for s5, s4, Laya and the greedy soup (s7, .7604), plus a 161-item Laya latency shard. The crown cites the holdout only as a tie (934 = 934), so it was decided on safety, not selected on the holdout.

## Caveats
- **Fixed:** the first run sent options with no description to Laya as raw snake_case keys. The corrected run gives both models the same English words on every affected item. Effect on Laya: wide_k error −15.8 pt, ood −4.6, order −1.0, pressure accuracy +2.6, fast-decisions −0.6, needle and noise unchanged. No conclusion flips. The first run's report is kept locally in `runs/v2laya/report_v1/`.
- The JevBench McNemar test is item-level, with no group CI. The yes/no balanced accuracy is pooled, not the series' per-family score.
- Laya 0.3.3 has no tournament or shortlist mode, which newer releases add (`doc/BASELINES.md`: Banking77 .425 → .610 with tournament). The wide_k and pressure results understate what the current Laya package can do.
- The Gate 1 suites are built from MayaZ's own sources (PAWS validation, CondaQA dev, V1 calib-dev). calib-holdout, proxy dev and yes/no dev follow MayaZ's training distribution and label templates.
- Laya ran in fp16 on the T4s for the accuracy sweep. JevBench ran in CPU fp32 and reproduces the published per-item results.
