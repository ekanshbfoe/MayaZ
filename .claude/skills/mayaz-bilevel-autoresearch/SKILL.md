---
name: mayaz-bilevel-autoresearch
description: Bilevel autoresearch for MayaZ — an outer loop that studies the inner autoresearch loop's traces, finds where its search is stuck, writes a new search mechanism (bandit, design of experiments, tabu list, etc.) as code, injects it into the inner loop's proposal step and keeps it only if it improves search efficiency. Use when an autoresearch campaign plateaus or repeats itself, or when the user asks for "bilevel autoresearch" / "meta-autoresearch".
---

# MayaZ bilevel autoresearch (outer loop)

Pattern from Qu & Lu, "Bilevel Autoresearch: Meta-Autoresearching Itself" (arXiv:2603.23420): the inner loop is ordinary autoresearch (propose → train → evaluate → keep/discard); the outer loop optimises **how the inner loop searches** by reading its code and traces, identifying bottlenecks, and generating new Python search mechanisms injected at runtime. In the paper, tuning parameters of the search without changing the mechanism gave no reliable gain; new mechanisms (from bandits, combinatorial optimisation, design of experiments) helped by breaking the LLM's habitual proposals.

Prerequisite: a running `mayaz-autoresearch` campaign with ≥ 2 generations in `results.tsv`. All of that skill's rules (immutable evaluator, calib-dev only, envelope, Kaggle-only compute) still apply; the outer loop adds no extra GPU budget beyond what the user approved.

## The mechanism interface
The inner loop's proposal step reads `research/<tag>/mechanism.py` if present:
```python
def propose(history: list[dict], k: int, rng) -> list[dict]:
    """history = parsed results.tsv rows (+ the diffs); return k proposals {"hypothesis", "patch_hint", "arm"}.
    The LLM still writes each recipe diff, guided by the proposals."""
```
Mechanisms are plain Python, numpy only, deterministic given `rng`, ≤ ~150 lines, and may not read or write anything outside `research/<tag>/` (no data, no evaluator, no network).

## Outer iteration (every G inner generations, G = 2–3)
1. **Trace analysis** of `results.tsv` and the kept/discarded diffs: repeated hypothesis families, share of crashes, keep-rate trend, which knobs were never touched, effect sizes vs noise floor. Write the diagnosis to `research/<tag>/outer_log.md` (aggregates and hypotheses only).
2. **Pick one bottleneck** and write one new mechanism for it, e.g.
   - UCB/Thompson bandit over hypothesis families (exploit what keeps, explore untried arms);
   - fractional-factorial / Latin-hypercube design over the numeric knobs instead of one-at-a-time edits;
   - tabu list + forced novelty (reject proposals too close to past discards);
   - successive halving: run more proposals at a smaller budget, promote the top ones to the full fixed budget (the fixed budget of the *scored* run stays unchanged).
3. **Evaluate the mechanism, not the recipe:** run the next inner generations with it; compare keep-rate and best-metric improvement per GPU-hour against the previous window (and against the noise floor). Keep the mechanism if it is better; otherwise revert to the previous one and log why.
4. Commit the mechanism and `outer_log.md` on the `ar/<tag>` branch (`ar-outer: <mechanism> (<efficiency a→b>)`, no co-author trailers).

## Guards
- One mechanism change per outer iteration, so its effect is attributable.
- The outer loop never changes the metric, the threshold, the budget per run, the splits or the envelope — those belong to the user via `program.md`.
- More comparisons on calib-dev mean more selection bias: report the total number of evaluated proposals in the final `REPORT.md`, and confirm the winner on calib_holdout once (sealed halves remain untouched until V2 verification).
- Stop with the inner loop's stop rules; additionally stop the outer loop after 3 mechanisms in a row fail to beat the window before them.
