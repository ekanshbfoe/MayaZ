# MayaZ V2 17M champion vs Laya (evaluation only, 2026-10-29)

Self-run evaluation, unofficial. JevBench numbers: "Self-run on JevBench public items, unofficial". The pressure set
is gazelle93's decision-models-under-pressure; only aggregates are reported, credited to gazelle93. ContractNLI,
pressure, and the other eval-only sets are private: these numbers must not appear in any public release (Phase 7).
Raw record: `doc/runs/v2_vs_laya.json` (aggregates only). Sealed halves were not opened. No training.

## Contestants
- **V2 champion: g20-nodrop-s5.** Crowned by an Opus / Sonnet / Haiku debate held on a clean slate (engineer
  request 2026-10-29): g20-nodrop unanimous, seed s5 by 2-1.
- **Shadow: g20-nodrop-s4**, Opus's vote.
- Both are 17M, fp32 ONNX, served through `app.inference.Model` on one ONNX thread.
- **Laya:** `convaiinnovations/laya`, Apache-2.0, 421M parameters.
  - Run with laya 0.3.3, the version behind its published .584, at revision 7b928d8, whose `model.safetensors` is identical to the 2026-09-19 checkpoint.
  - It goes through its own `predict` API; scripts/laya_predict.py does the item mapping.
  - Accuracy ran on 2 sessions of T4 x2 (fp16, as the package runs on Turing). JevBench and latency ran on CPU.

**Parity checks:**
- Laya's self-run JevBench matches its published per-item results on 231/231 items.
- The champion's proxy and yes/no scores equal the stored g20 scores exactly.
- Its Gate 1 errors equal the g20 ratchet's per-seed readings.

## Results: Laya vs the champion (deltas are s5 − Laya)
Accuracy deltas come with a 95% group-bootstrap CI and the exact McNemar p. Gate 1 deltas are on error, where a negative number means MayaZ is better.

**Neutral ground** (neither model trained on these):

| Set | n | Laya | g20-s5 | g20-s4 | Δ s5 | p |
|---|---|---|---|---|---|---|
| JevBench public-231 | 231 | **.584** | .420 | .407 | −16.5 | 1e-4 |
| PAWS diagnose half | 3,979 | **.902** | .813 | .808 | −8.9 [−10.4, −7.6] | 3e-37 |
| fast-decisions | 2,407 | **.612** | .501 | .484 | −11.0 [−13.5, −8.6] | 1e-19 |
| pressure (gazelle93) | 5,844 | **.618** | .556 | .583 | −6.1 [−9.3, −3.4] | 2e-16 |
| ContractNLI (private) | 1,037 | .450 | .412 | **.475** | −3.9 [−8.4, +0.4] | .04 |
| CondaQA diagnose half | 3,701 | **.442** | .422 | .389 | −2.0 [−4.7, +0.6] | .07 |
| prompt-injections | 98 | .684 | **.745** | .714 | +6.1 [−9.2, +20.4] | .4 |

- JevBench by file, Laya vs s5: original .694 / .444, easy .958 / .708, hard .351 / .279.
- Laya could not answer 974 of the 5,844 pressure items (its option list overflowed the 192-token head budget), and those were scored at chance. It still leads on pressure.

**MayaZ-built Gate 1 suites (error):**

| Slice | Laya | g20-s5 | g20-s4 | Δ s5 [95% CI] |
|---|---|---|---|---|
| wide_k (up to 128 options) | .429 | **.130** | .114 | −29.9 [−35.6, −24.2] |
| order (permutation flips) | .280 | **.000** | .000 | −28.0 [−32.9, −22.7] |
| ood ("none of these") | .372 | **.086** | .090 | −28.6 [−33.4, −24.0] |
| applies | .185 | **.113** | .127 | −7.2 [−9.7, −5.1] |
| needle (long context) | .629 | **.554** | .521 | −7.5 [−15.0, +0.0] |
| CondaQA | .585 | .542 | .606 | −4.3 [−9.5, +0.5] |
| noise | .152 | .134 | .142 | −1.8 [−4.7, +1.1] |
| PAWS | **.123** | .160 | .174 | +3.7 [+1.7, +5.7] |
| injection | **.012** | .165 | .080 | +15.3 [+7.1, +23.1] |

**Home turf** (the MayaZ training distribution):

| Set | Laya | g20-s5 | Δ s5 |
|---|---|---|---|
| calib-holdout (one-time use) | .658 | **.764** | +10.5 [+6.9, +14.2], p 1e-10 |
| yes/no dev (balanced accuracy) | **.698** | .647 | accuracy −11.4 [−14.6, −8.2] |
| proxy dev (selection / all families) | **.647 / .608** | .621 / .536 | accuracy −9.8 [−12.6, −7.1] |

**Calibration:**
- As shipped, MayaZ has the lower ECE on 7 of 9 sets.
- Laya's per-type temperatures, refitted on calib-dev, hit the 5.0 clamp: it is strongly overconfident on MayaZ's distribution. That refit transfers badly to the neutral sets; on PAWS, ECE goes from .027 to .172.
- MayaZ's refit temperature is about 1.0, which confirms its shipped temperatures.

**Efficiency (1 CPU core):**

| | g20-s5 | Laya |
|---|---|---|
| Parameters | 17M | 421M (25×) |
| Peak RSS | 336 MB | 2,950 MB at 1 thread (8.8×) |
| Latency p50 / p95 | 26 / 357 ms | 1,530 / 5,041 ms at 1 thread (59× at p50); 0.94 / 4.23 s at 4 threads |
| Fits Render free (512 MB, 0.1 vCPU) | yes | no |

## Reading
1. **Capability: Laya is the stronger model.** It wins JevBench by 16.5 pt, and the V2 victory condition (≥ .584) is not met. It also wins 4 of the 6 neutral diagnose sets, the yes/no and proxy dev sets, and Gate 1 PAWS and injection. MayaZ's one clear home-turf win, calib-holdout +10.5, is on its own training distribution.
2. **Structure: MayaZ is stronger by a wide margin.**
   - It is exactly permutation-invariant (0% order flips against Laya's 28%).
   - It picks "none of these" on out-of-distribution input (ood error .086 vs .372).
   - It scales to 128 options (wide_k .130 vs .429), where Laya 0.3.3, which has no tournament mode, overflows.
   - It is better on applies and long-context needle.
3. **Deployment: only MayaZ fits the target box.** At 9× less memory and about 60× lower median latency on one core, it is the only model of the two that runs on Render free.
4. **Champion vs shadow:** the two seeds tie overall.
   - s4 is better on injection (.080 vs .165), ContractNLI and pressure.
   - s5 is better on CondaQA, JevBench (+1.3) and fast-decisions.
   - The seed split stays open.

## Caveats
- Laya 0.3.3 has no tournament or shortlist mode, which newer releases add (`doc/BASELINES.md`: Banking77 .425 → .610 with tournament). The wide_k and pressure results understate what the current Laya package can do.
- The Gate 1 suites are built from MayaZ's own sources (PAWS validation, CondaQA dev, V1 calib-dev). calib-holdout, proxy dev and yes/no dev follow MayaZ's training distribution and label templates.
- Laya ran in fp16 on the T4s for the accuracy sweep. JevBench ran in CPU fp32 and reproduces the published per-item results.
