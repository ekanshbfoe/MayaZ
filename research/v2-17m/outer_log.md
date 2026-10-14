# V2 17M: bilevel outer loop log

## Outer iteration 1 (2026-10-14, after g1-g3: 3 failed generations in a row)

### Trace analysis (results.tsv, judged_g1..g3, aggregates only)
- **13 judged candidates, 0 keeps.** In every judged candidate the ratchet failed on the same criteria:
  - wide_k error regressed (+0.06 to +0.19 against M0's .124);
  - calib-dev was below the bar.
  - Exception: g3-kd-ht6 passed JevBench (.476 vs .424).
- **Targeted modes are not the bottleneck.** From g3, these improved far beyond the noise floor in every candidate: PAWS error −0.33, injection −0.24 to −0.57, OOD −0.37 to −0.40, applies −0.30.
- **Hypothesis families tried:**
  - optimisation: lr 5e-5 / 1e-4 / 2e-4; 3 / 5 / 6 epochs;
  - loss terms: yes/no prior adjustment + band penalty; group consistency + margin;
  - render: head-and-tail;
  - labels: flattened vs natural; KD.
- **Effect sizes:**

  | Change | Effect | Relative to noise floor |
  |---|---|---|
  | KD | calib-dev +2 pt (.743 → .762) | > floor .008 |
  | lr / epochs (g1 → g2) | calib-dev +5 pt | > floor |
  | Head-and-tail | calib-dev −1.2 pt, wide_k +0.04 | consistently worse |
  | Group terms | ±0 on calib-dev | within floor |

- **Knobs never touched:** the mixture composition.
  - Neither V1 nor V2 trains on K > 64, so Gate 1 K=128 is extrapolation. M0 extrapolates to .80 there; V2 models reach .57-.64.
  - V2 has 32-33% fewer 6-20 and 21-64 option items than V1 (3,016 vs 4,464 at 21-64), because the binary blocks displaced them. The share of binary items rose from 38% to 44%.
  - The wide_k regression concentrates at K=128 (near128 .81 → .57-.62; random128 .79 → .64). At K ≤ 64 KD almost closed the gap.
  - 15% of base choice items carry a NOTA distractor. Its effect on wide lists is unmeasured.

### Bottleneck
The inner loop proposes one or two recipe edits per candidate from the same few families. The binding constraint (wide-K, in-distribution accuracy) depends on the data mixture, which no proposal varied.

### Mechanism 1: fractional-factorial mixture screening (`mechanism.py`)
- Three data factors in a 2^(3-1) half fraction (I = ABC):
  - A: wide lists, 0 vs 3,000 items (K 24-64, near/random, from V1 train intents);
  - B: NOTA distractor rate, 0.15 vs 0;
  - C: binary share, PAWS 4,000 + applies 2,000 vs 2,500 + 1,000.
- These are crossed with D: epochs, 5 vs 6.
- That makes 8 Step-0 candidates in one generation (g4). The recipe is otherwise g3-kd-grp: KD, group terms, natural labels, lr 1e-4.
- Run order is randomised. Main effects come from `main_effects()` on calib-dev, wide_k error and JevBench. A, B and C are aliased with two-factor interactions (resolution III), which is acceptable for screening.

**Evaluation of the mechanism**, compared with the window g1-g3:
- keep rate (0/13 so far);
- best calib-dev per GPU-hour;
- whether any main effect exceeds the noise floor.

The mechanism is kept if g4 or g5 produces a keep or a factor effect above the floor. Otherwise it is reverted, with the reason logged here.

**Guards:** the metric, thresholds, splits and the 50k cap are unchanged. Every data variant is exactly 50,000 items from train splits, overlap-checked against Gate 1 / eval / calib by the builder.

### Realised design (g4 data variants, exactly 50,000 items each; `data/mayaz_v2_17m/report_train_f*.json`)
| variant | A wide | B NOTA off | C low binary | wide items | binary (PAWS + applies) | noise views |
|---|---|---|---|---|---|---|
| f1 | - | - | + | 0 | 4,788 | 4,921 |
| f2 | + | - | - | 2,998 | 6,696 | 1,975 |
| f3 | - | + | - | 0 | 7,731 | 1,970 |
| f4 | + | + | + | 2,998 | 4,207 | 2,952 |

The builder's `--exact` top-up refills freed slots with PAWS, and the base pool is capped at about 31.5k after overlap drops. So C+ is realised as "binary items swapped for noise views of base items" (`--noise 5000` / `3000`). C therefore measures that swap.
