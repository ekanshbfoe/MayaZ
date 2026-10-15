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

### g4 result (8 candidates, 66 min wall time, ~1.1 GPU-h): 0 keeps
| cid | calib-dev | wide_k Δ err | condaqa Δ err | injection Δ err | JevBench |
|---|---|---|---|---|---|
| g4-f1-e5 | .741 | +.029 | −.030 | −.143 | .450 |
| g4-f1-e6 | .766 | +.067 | −.025 | −.343 | .442 |
| g4-f2-e5 | .745 | +.037 | −.024 | −.247 | .433 |
| g4-f2-e6 | .744 | +.066 | −.037 | −.303 | .429 |
| g4-f3-e5 | .749 | +.069 | −.035 | −.180 | .433 |
| g4-f3-e6 | .754 | +.066 | −.028 | −.115 | .450 |
| g4-f4-e5 | .748 | +.030 | −.022 | −.270 | .437 |
| g4-f4-e6 | .765 | +.069 | −.037 | −.052 | .429 |

Main effects (mean high − mean low; `mechanism.main_effects`), against the single-run floors (calib-dev .01, wide_k .036, injection .097):

| factor | calib-dev | wide_k err | injection err | JevBench |
|---|---|---|---|---|
| A wide lists 0 → 3,000 | −.002 | −.007 | −.023 | −.012 |
| B NOTA .15 → 0 | +.005 | +.009 | **+.105** | −.001 |
| C binary → noise views | +.007 | −.011 | +.009 | +.003 |
| D epochs 5 → 6 | **+.011** | +.026 | +.007 | −.001 |

- Two effects reach the floor: 6 epochs lifts calib-dev (+1.1 pt) but costs wide-K (+2.6 pt error, under the floor); NOTA off hurts injection.
- Wide lists of K 24-64 did nothing for wide_k: the K=128 cells stay at .60-.74 against M0's .79-.81. CondaQA never moved beyond its floor in any of 21 V2 candidates.
- Keep rule: an effect above the floor occurred, so mechanism 1 is kept for one more generation.

### Root cause found while reading the g4 wide_k cells (new failure mode F10: builder dedupe)
M0 beats every g4 candidate at small K too (near2 .94 vs .90-.93, near8 .89 vs .82-.86), so the gap is in-distribution, not only K=128 extrapolation.
V1 train holds **two views of every intent row** (banking77, clinc150, massive, cfpb, dbpedia14, go_emotions): the same state and question with two different option counts (e.g. `banking77/train/1#2` with K=2 and `#6-20` with K=20; 4,881 such pairs in banking77 + clinc150 alone).
`v2mix.base_subset` deduplicates on (state, question, type), ignoring the options, so it kept one view per row and **halved those six sources** (banking77 5,296 → 2,648, clinc150 4,466 → 2,231, …). That also explains the 32% shortfall at 21-64 options found in iteration 1.
Fix: the dedupe key includes the option keys. This is an inner-loop data fix, applied to every g5 candidate, not a factor.

### g5 design (mechanism 1 kept; full 2^3, every candidate has the F10 fix)
All variants: KD, NOTA .15, no wide block, PAWS 2,500 (+ PAWS-Wiki top-up), applies 1,000, OOD 2,000, injection 1 per item; exactly 50,000 items (`report_train_h*.json`).

| variant | A CondaQA off | B noise off | base | CondaQA | noise | base banking77 / clinc150 | base items with 21-64 options |
|---|---|---|---|---|---|---|---|
| h1 | - | - | 35,124 | 5,720 | 1,972 | 4,230 / 3,563 | 3,598 |
| h2 | - | + | 37,104 | 5,720 | 0 | 4,468 / 3,763 | 3,795 |
| h3 | + | - | 40,752 | 0 | 1,980 | 4,910 / 4,137 | 4,178 |
| h4 | + | + | 42,744 | 0 | 0 | 5,148 / 4,337 | 4,386 |

Crossed with C: epochs 5/6, which gives 8 candidates. Targets are pre-registered as paws, injection and ood, the modes the kept blocks address and that improved beyond the floor in g3-g4. wide_k and CondaQA are held to no regression against M0 through G1_others. The hypothesis is that restoring the base recovers calib-dev and wide_k to M0's level, rather than beating it.

### g5 result: 2 keeps out of 8 (first V2 keeps); M1 = g5-h3-e6
| cid | verdict | calib-dev | wide_k err (M0 .124) | CondaQA err (M0 .540) | JevBench (M0 .424) |
|---|---|---|---|---|---|
| g5-h1-e5 | FAIL | .761 | .156 | .496 | .403 |
| g5-h1-e6 | FAIL | .760 | .178 | .496 | .424 |
| g5-h2-e5 | FAIL | .762 | .170 | .508 | .385 |
| g5-h2-e6 | FAIL | .748 | .173 | .522 | .424 |
| g5-h3-e5 | FAIL (CondaQA +.044) | .781 | .119 | .584 | .472 |
| **g5-h3-e6** | **PASS, promoted** | .781 | .143 | .526 | .429 |
| g5-h4-e5 | PASS | .783 | .134 | .548 | .424 |
| g5-h4-e6 | FAIL (JevBench lower bound −7.8 pt) | .776 | .133 | .569 | .407 |

Main effects (full 2^3, no aliasing):

| factor | calib-dev | wide_k err | CondaQA err | JevBench |
|---|---|---|---|---|
| A CondaQA block off | **+.023** | **−.037** | **+.052** | +.024 |
| B noise views off | −.004 | +.004 | +.011 | −.022 |
| C 6 epochs | −.006 | +.012 | −.006 | .000 |

- **The F10 fix together with dropping CondaQA restores in-distribution accuracy to M0's level** (calib-dev .776-.783 against M0's holdout .776), while keeping the V2 gains: PAWS error −.29 to −.31, injection −.52 to −.60, OOD −.37 to −.39.
- The CondaQA block costs 2.3 pt of calib-dev and 3.7 pt of wide-K error, and buys only about 5 pt of CondaQA error.
- **M1 = g5-h3-e6.** Among the two keeps, the tie-break chose it on JevBench .429 vs .424.
- Bench at 10% CPU on calib-dev items: p50/p95 605/2,602 ms vs M0 604/2,710; peak RSS 299 MB (JevBench run) and 232 MB (server bench).
- **Mechanism 1 is kept**, by its rule: g5 produced keeps. Window g1-g3: 0 keeps out of 13, about 3 GPU-h. Window g4-g5: 2 keeps out of 16, about 2.4 GPU-h.
- The count of failed generations in a row resets to 0.
- **Caveat:** 8 comparisons in one generation, and JevBench is used for selection, both disclosed. The CondaQA criterion is no-regression, which h3-e6 meets at .526 vs .540.
- **Next baseline:** M1's calib-dev .781, so the cut is .771.

### g6 design (against M1; data base h3, 6 epochs, recipe of M1)
Full 2^3:
- A: a CondaQA block of 2,000 items (whole edit groups, `--condaqa-n`) vs none;
- B: lr_encoder 2e-4 vs 1e-4;
- C: 4,000 noise views vs 2,000.

Each candidate declares as targets the slices its high levels address: A → condaqa (floor .01, M1 .526), B → wide_k, C → noise (floor .019, M1 .114).
The all-low arm is M1's recipe at seed 1. It is a replicate for the floor and is not judged.
Data files: h3 (A−C−), j2 (A−C+), j3 (A+C−), j4 (A+C+), exactly 50,000 items each.

### g6 result: 0 keeps out of 7 judged (against M1)
| cid | verdict | calib-dev | CondaQA err | wide_k err | noise err | injection err | JevBench |
|---|---|---|---|---|---|---|---|
| M1 = g5-h3-e6 (seed 0) | — | .781 | .526 | .143 | .114 | .105 | .429 |
| g6-h3-lr1 (M1 recipe, seed 1) | replicate | .758 | .743 | .134 | .140 | .192 | .424 |
| g6-h3-lr2 | FAIL (target wide_k −.024 < floor .036) | .775 | .535 | .119 | .118 | .140 | .437 |
| g6-j2-lr1 | FAIL | .776 | .538 | .148 | .139 | .365 | .403 |
| g6-j2-lr2 | FAIL | .767 | .551 | .137 | .119 | .122 | .437 |
| g6-j3-lr1 | FAIL | .757 | .500 | .147 | .149 | .293 | .433 |
| g6-j3-lr2 | FAIL | .761 | .524 | .118 | .121 | .432 | .459 |
| g6-j4-lr1 | FAIL | .763 | .504 | .139 | .142 | .393 | .416 |
| g6-j4-lr2 | FAIL | .765 | .499 | .137 | .112 | .387 | .463 |

Main effects:
- A, the CondaQA 2k block: injection error **+.17**, PAWS +.04, CondaQA −.08. The CondaQA figure is inflated by the replicate's .743. The block crowds out injection.
- B, lr 2e-4: JevBench **+.030**, noise −.025, wide −.014, calib-dev +.004.
- C, noise 4k: injection +.05, everything else within ±.01.

**Finding: the seed spread of the current recipe is far above the g1 noise floor.** M1 and its seed-1 replicate differ by:

| metric | M1 vs seed 1 | g1 floor |
|---|---|---|
| calib-dev | .023 | .008 |
| CondaQA | .217 | .01 |
| injection | .087 | .097 |
| noise | .026 | .019 |

M1 was the best of 8 runs, so its scores carry a winner's-curse bias, as M0's calib-dev .785 did. The ratchet is still safe: it cannot promote on noise. But against a lucky M1 it is biased toward FAIL, which is a plateau risk.

The floor and the bar are the engineer's call, so they are not changed here. g7 measures the per-recipe seed spread that such a decision needs.

### g7 design: replicates (measurement generation) plus an lr ladder
All runs use data h3, 6 epochs and M1's group terms:
- M1 recipe (lr 1e-4) at seeds 2, 3, 4: replicates, not judged. Together with M1 (seed 0) and g6-h3-lr1 (seed 1), that gives 5 seeds.
- lr 2e-4 at seeds 1, 2: with g6-h3-lr2 (seed 0), 3 seeds.
- lr 3e-4 at seeds 0, 1, 2.

The lr runs pre-register target wide_k (the lr effect in g6: −.014; g6-h3-lr2 −.024). Replicates carry no targets, so a lucky seed of M1's own recipe can never be promoted.

### g7 result and g8 design
- g7: 0 keeps out of 5 judged. The per-recipe seed spread is in `seed_spread_g5-g7.json`.
- lr 2e-4 beats M1's recipe on the mean: calib-dev .775 vs .770, JevBench .457 vs .418, wide_k .111 vs .129, CondaQA .525 vs .592.
- lr 3e-4 destabilises injection and PAWS.
- g7-lr2-s1 met its target (wide_k −.048) but lost to M1's lucky injection (.105) and OOD (.081) draws.
- g8, on the lr 2e-4 recipe: 2^2 over A (all 4 injection training wordings, F11) and B (OOD 3,000 vs 2,000), two seeds per cell.
- The all-low cell is an lr 2e-4 replicate at seeds 3 and 4 and is not judged; with them, the lr 2e-4 recipe has 5 seeds.

### g8 result and g9 design
- g8: 0 keeps out of 6 judged, the first generation judged against a seed-mean baseline.
- F11: all 4 injection wordings fix injection stability on their own (k2: .032/.093). Combined with OOD 3k they do not (k4).
- F12: PAWS is learned or not per seed at lr ≥ 2e-4 (the failed seeds hedge at chance), while lr 1e-4 is stable in 5 out of 5 seeds.
- The injection floor measured from M1's recipe (.21) is so wide that the injection fix cannot count as a target; it counts only through stability in later baselines.
- g9: two recipes on data k2, 6 epochs, 4 seeds each:
  - lr 1.5e-4;
  - lr 2e-4 with band penalty .5.
- Both pre-register wide_k. With 4 seeds each, a promoted recipe arrives with its own replicated baseline.
- Budget: about 2.25 h of the 10 h V2 week remain. That covers g9 and one more generation, and then V2 pauses for the next account or the 2026-10-17 reset.

### g9 result: 0 keeps out of 8 (against the M1-recipe 5-seed mean). GPU runs paused (quota 28.5 / 30 h; engineer instruction)
| recipe (data k2, 4 seeds) | calib-dev | JevBench | wide_k err | PAWS err | injection err | OOD err | CondaQA err |
|---|---|---|---|---|---|---|---|
| baseline: M1 recipe (h3, lr 1e-4), 5 seeds | .770 | .418 | .129 | .216 | .216 | .092 | .592 |
| lr 1.5e-4 | .764 | .438 | .137 | .248 (.173-.331) | .299 (.027-.807) | .090 | .622 |
| lr 2e-4 + band .5 | .763 | .435 | .137 | .273 (.180-.457) | .157 (.027-.312) | .097 | .578 |

- Neither recipe met its wide_k target; on k2 the injection block displaces base items.
- F11 and F12 both recur (FAILURE_MODES.md). The yes/no slices (PAWS, injection, CondaQA) stay seed-unstable at every recipe tried except lr 1e-4 on PAWS.
- **The run of failed generations is g6, g7, g8, g9 (4 in a row).** Mechanism 1 (factorial screening) did not beat its own window after g5.
- Per the bilevel rule, the next outer iteration should change the mechanism, not the factors. Candidates:
  - seed-robust selection: rank recipes by their mean over at least 3 seeds before any single run is judged;
  - stability levers for yes/no learning: a longer warmup or lower head lr for the noul types, larger PAWS / injection blocks within the cap, an EMA of weights;
  - the untried structural knobs.
