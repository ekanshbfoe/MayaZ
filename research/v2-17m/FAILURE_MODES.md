# 17M failure modes: V1 baseline L1-L8, plus discoveries (PLAN.md, Dynamic Failure Discovery)

The baseline modes L1-L8 come from `doc/V2_ROADMAP.md`. M0 Gate 1 numbers are in `doc/runs/v2_17m_M0.json`.

## F9: in-distribution choice regression under the V2 mixture (found in g1, 2026-10-14)

- **Evidence.** Every g1 candidate (M1 ×3 seeds, `yn`, `grp`, `ht`) regressed against M0 (shipped 17M):
  - calib-dev accuracy fell from 0.785 to 0.684–0.692;
  - wide-K error rose from 0.124 to 0.29–0.31.
  - Meanwhile the targeted modes improved strongly on M1 (seed 0):

    | Gate 1 slice | M0 error | M1 error |
    |---|---|---|
    | PAWS | 0.491 | 0.276 |
    | applies | 0.404 | 0.149 |
    | OOD | 0.465 | 0.052 |
    | injection | 0.708 | 0.185 |

  - By type, M1 calib-dev accuracy was 0.730 for choice, 0.663 for noul and 0.497 for score.
- **Root-cause hypotheses**, tested in g2:
  1. **Optimisation:** V2 used the 32M learning rate (lr_encoder 5e-5, 3 epochs). The shipped 17M was trained at 1e-4 for 5 epochs, and the published Ettin-17M recipe uses about 2.4e-4.
  2. **Data:** the V1 base was cut from 44.5k to 26.9k items, and its labels were flattened. The calib-dev and wide-K label spaces keep their natural priors and many labels per source, so the model saw fewer examples per label.
  3. **Teacher:** M0 was also distilled from 68M (KD, +1.8 pt). V2 does not use that, because of the one-tier-at-a-time rule. This part of the gap is expected.
- **Fix candidates:** lr 1e-4 or 2e-4 for 5 epochs, combined with data variant B (`train_b.jsonl`: natural labels, 31.5k base, smaller extra blocks). Each runs with and without the group terms.
- **Outcome of g2-g4:**
  - Hypothesis 1: lr 1e-4 / 5 epochs gave calib-dev +5 pt.
  - Hypothesis 3: KD from the cross-fit 68M teachers (as for M0) gave a further +2 pt.
  - The rest of the gap traced to F10, which is part of hypothesis 2.

## F10: builder dedupe drops one option-count view per intent row (found in g4, 2026-10-14)

- **Evidence.** M0 beats every g4 candidate at small K, not only at K=128:

  | wide_k cell | M0 | g4 candidates |
  |---|---|---|
  | near2 | .94 | .90-.93 |
  | near8 | .89 | .82-.86 |

  So the gap is in-distribution intent accuracy, the same signal as calib-dev (clinc150 .919 for M0 vs .71-.79).
- **Root cause.**
  - V1 train renders every intent row twice, with different option counts: the same state and question with K=2 and K=20, for example, as in `banking77/train/1#2` and `#6-20`.
  - `v2mix.base_subset` deduplicated on (state, question, type), ignoring the options, so it kept one view per row.
  - Every V2 base (g1-g4) therefore had half of V1's banking77, clinc150, massive, cfpb, dbpedia14 and go_emotions, with 32% fewer items at 21-64 options.
- **Fix** (commit `c116afe`): the dedupe key includes the option keys. `--legacy-dedupe` rebuilds the g1-g4 data byte for byte. The g5 variants h1-h4 carry the fix: banking77 4.2-5.1k items vs 2.6k in g4.
- **Test:** `tests/data/test_v2mix.py::test_base_subset_keeps_every_option_count_view_of_a_row`.

## F11: injection detection unstable across seeds (found in g6-g7, 2026-10-15)

- **Evidence.** The same recipe gives very different injection errors depending on the seed:
  - M1 recipe (lr 1e-4), 5 seeds: .105, .192, .553, .112, .117.
  - lr 2e-4, 3 seeds: .140, .260, .177.
- The swing comes from Gate 1's held-out question wordings 1-3. Recall on wording 1 ranges .29-.92 across seeds, while V1's own wording 0 stays at .72-.97.
- **Root-cause hypothesis.** g4-g7 used `--inj-per-item 1`, so every injection item was trained with V1's single wording only. Generalising to new wordings then depends on the seed.
- **Fix candidate (g8).** Use all 4 training wordings per item (`--inj-per-item 4`: 4,364 items instead of 1,091). The training wordings are distinct from Gate 1's held-out wordings 1-3; only V1's own wording 0 is shared, and it has always been trained on.
- **Outcome (g8).** All 4 wordings (`train_k2`) cut injection error to .032/.093, with held-out-wording recall .91-.98 in both seeds. Combined with OOD 3k (`train_k4`) it collapsed again (.29/.70); the interaction is unresolved with two seeds.

## F12: PAWS is learned or not depending on the seed, at encoder lr ≥ 2e-4 (found in g7-g8, 2026-10-15)

- **Evidence.** PAWS error by encoder learning rate:

  | encoder lr | PAWS error across seeds |
  |---|---|
  | 1e-4 (5 seeds) | .181-.262 |
  | 2e-4 (7 seeds) | .196-.480 |
  | 3e-4 (3 seeds) | .258-.465 |

- **The failed seeds hedge rather than collapse.**
  - Their yes-rate stays .47-.51, against a gold rate of .50.
  - The share of P(yes) in .2-.8 rises from .16-.18 to .48-.57, and the error sits at chance.
  - So the paraphrase distinction is simply not learned in those runs. It is an optimisation lottery at the higher learning rate.
- **Fix candidates (g9).**
  - lr 1.5e-4;
  - lr 2e-4 with the yes/no band penalty (`band_weight` .5), which penalises probabilities in the hedging band.
- **g9 update (2026-10-15): F11 is not fixed.** On `train_k2` (all 4 wordings), injection error across 8 more seeds:
  - lr 1.5e-4: .027, .138, .223, .807;
  - lr 2e-4 + band .5: .232, .027, .312, .058.
  - g8's two good seeds (.032 / .093) did not replicate. More training wordings lower the median but not the seed variance.
- **g9 update (2026-10-15): F12 is not fixed.**
  - lr 1.5e-4: PAWS error .173-.331, hedge share .15-.41.
  - lr 2e-4 + yes/no band penalty .5: PAWS error .180-.457; one seed hedges (share .47) despite the penalty.
  - Only lr 1e-4 (5 out of 5 seeds on h3) has not shown the failure.
- **Side effect of k2.** The 4,364 injection items displace base items: wide-K error .137 for both g9 recipes on k2, against .120 for lr 2e-4 on h3.
