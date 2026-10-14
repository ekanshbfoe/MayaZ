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
