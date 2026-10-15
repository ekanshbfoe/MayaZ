# MayaZ V2: Research & Architecture Dossier, 17M tier (g1–g9)

Status as of 2026-10-15. Aggregates only; no benchmark item text. JevBench numbers are self-run on the 231 public items, unofficial, and were used for model selection (disclosed).

## 0. System summary

- **Task.** Decision model: given a `state` (text), a `question` and K options, output a probability distribution over the options.
  - Item types: `choice` (pick one), `noul` (yes/no), `score` (ordinal).
- **Backbone.** `jhu-clsp/ettin-encoder-17m`, a ModernBERT-style encoder with sliding-window local attention plus global layers.
- **Head.**
  - Parallel option layout: every option's tokens start at the same position id.
  - Boundary-pointer / bilinear readout: each option's span boundary states are scored against a pooled query.
  - Final LayerNorm, then masked softmax.
- **Training.** Soft cross-entropy only (no RL term). Optional auxiliary terms: group consistency (symmetric KL), group margin hinge, yes/no band penalty.
- **Serving.**
  - ONNX opset 17, fp32 (weight-only INT8 MatMulNBits available).
  - FastAPI + ONNX Runtime with no torch: one worker, one thread.
  - Target host: 512 MB RAM / 0.1 vCPU.
  - Post-hoc temperatures per cardinality bucket {2, 3–5, 6–20, 21+}.
- **Render budget.**
  - `max_positions` 512: the position span of shared tokens plus the longest option.
  - `max_tokens` 1,536: all options side by side.
  - Option cap 48 tokens, question cap 64 tokens.
  - Training schema: at most 64 options per item.
- **Data cap.** 17M tier at most 50,000 training items, $0 budget, train splits only.
- **Compute.** Kaggle 2×T4. One fused kernel per generation trains and gates about 8 candidates in about 66 min (about 1.1 GPU-h).
- **Runs.** 63 Step-0 runs over g1–g9. Every run starts from a fresh pretrained backbone with a new head; there is never fine-tuning on a previous MayaZ checkpoint.

## 1. Current baseline M1 (= g5-h3-e6, promoted in g5)

### 1.1 Recipe
- **Backbone:** fresh `ettin-encoder-17m`, new head (Step 0).
- **Optimisation:**
  - lr_encoder 1e-4, lr_head 3e-4, cosine schedule, 5% warmup;
  - effective batch 64 items, token budget 16,384 per micro-batch;
  - fp16, grad clip 1.0, weight decay 0.01;
  - 6 epochs.
- **Auxiliary loss:** consistency .5, margin .5 (both over contrast groups).
- **Data** (`train_h3`, exactly 50,000 items):

  | Block | Items | Content |
  |---|---|---|
  | V1 base | 40,752 | Natural label distribution, F10 fix applied: both option-count views of each intent row kept. 15% of choice items carry a NOTA distractor. |
  | PAWS-Wiki train | 3,177 | Yes/no paraphrase, human gold, yes-rate balanced per template; includes top-up to exactly 50k. |
  | OOD / unrelated | 2,000 | Unrelated states against train option sets. |
  | Noise views | 1,980 | Typo / slang / grammar perturbations of base items. |
  | Applies | 1,000 | Yes/no "does label X apply". |
  | Injection / jailbreak | 1,091 | One question wording per item. |
  | CondaQA | 0 | Removed in g5; see §4. |

- **Knowledge distillation on the V1 base.** Target = 0.5·t_V1 + 0.5·softmax(z/2), where z are out-of-fold logits from cross-fit 68M teachers. The gold margin is kept.

### 1.2 Scores

| Metric | M0 (shipped V1 17M) | M1 | M1 recipe, mean of 5 seeds |
|---|---|---|---|
| calib-dev accuracy (n=1,315) | .785 (selected; holdout .776) | **.781** | .770 ± .015 |
| JevBench public 231, accuracy, setting C | .424 | **.429** | .418 ± .011 |
| JevBench easy / original / hard file | .604 / .458 / .324 | .729 / .444 / .288 | — |
| JevBench Brier / ECE | .657 / .145 | .657 / .169 | — |

Gate 1 errors (lower is better):

| Gate 1 slice | M0 | M1 | M1 recipe, mean of 5 seeds |
|---|---|---|---|
| PAWS | .491 | .181 | .216 |
| applies | .404 | .118 | .116 |
| injection | .708 | .105 | .216 (range .105–.553) |
| OOD (forced fit) | .465 | .081 | .092 |
| noise | .149 | .114 | .128 |
| wide-K | .124 | .143 | .129 |
| CondaQA | .540 | .526 | .592 |
| needle (long input) | .625 | .604 | .639 |
| order (flip rate) | 0 | 0 | 0 |

Serving under 10% CPU / 512 MB, fp32 ONNX, 200 calib-dev requests, measured on the same machine back to back:

| | M0 | M1 |
|---|---|---|
| p50 / p95 latency | 604 / 2,710 ms | 605 / 2,602 ms |
| peak RSS, server bench | 267 MB | 232 MB |
| peak RSS, JevBench run | 276 MB | 299 MB |
| parity (max \|Δp\|) | 0 | 0 |

**Caveat.** M1 is the best of 8 runs and sits at the top of its own recipe's seed range (calib-dev .754–.789, injection .105–.553). Its single-run scores are inflated by selection. The recipe's mean is the fair reference, and the ratchet now uses it (§5).

## 2. Limits: established vs. not established

### 2.1 Established
- **Context truncation (L3 / needle).**
  - `max_positions` 512. States longer than the remaining budget are cut, by default keeping the head.
  - Needle error at 600 / 1,200 / 2,400 filler words: M1 .575 / .588 / .650, against a chance-like floor. Mixture changes do not move it (needle error .60–.66 in every V2 run).
  - On JevBench, 53 of the 111 hard-file items exceed the budget (max 3,513 tokens; V1 keeps about the first 35%). Accuracy is .23–.34 on truncated items vs .45–.57 on untruncated ones.
  - The hard file is 48% of the public set and is where M1 is weakest (.288).
  - Head-and-tail truncation (keep head + tail, gap marker) was tested in g2/g3: calib-dev −1.2 pt, wide-K error +4 pt. Not adopted.
  - Data volume cannot fix information that is never in the input. The remedies are architectural or system-level (§6).
- **Option-count extrapolation.**
  - Training items have at most 64 options; Gate 1 wide-K includes K=128.
  - M1 accuracy at K=2 / 8 / 32 / 64 / 128 on near distractors: .89 / .88 / .82 / .78 / .74 (M0 .94 / .89 / .86 / .82 / .81).
  - Adding 3,000 training lists at K 24–64 had no effect on K=128 (g4 main effect −.007).
- **Memory grows with input length.** V1 diagnostics: 32M peaks at 494 MB and 68M at 820 MB on long JevBench items, against a 400 MB RSS budget on the 512 MB host. 17M is within budget (299 MB) at 512 positions.
- **Seed variance on binary (yes/no) slices exceeds most effect sizes.**
  - Same recipe, different seed: injection error .105–.553, PAWS .181–.480 (at lr 2e-4), CondaQA .508–.743.
  - Calib-dev seed SD is about .015.
  - Single-run comparisons are unreliable; see §3 F11/F12 and §5.

### 2.2 Not established
- **A 17M capacity wall has not been shown.** PLAN.md defines saturation as every authorised mechanism tried, with gains within the noise floor over at least 2 bilevel cycles, and that is not met. The evidence so far:
  - Every V2 gain came from data and optimisation fixes (F10, KD, lr / epochs, block composition), not from model size.
  - The binding constraints in g6–g9 are seed instability (F11, F12) and truncation, not underfitting. Train loss and calib-dev keep improving with lr / epochs up to the point where instability appears.
  - Authorised structural mechanisms not yet tried:
    - segment embeddings;
    - an injection head;
    - template-id logit adjustment as a model feature;
    - a shared-state attention mask;
    - banded / chunked attention for long context;
    - length curriculum to 1k / 2k;
    - listwise hard-negative loss.
- **The V1 family is a scale reference only.** V1 17M / 32M / 68M on JevBench public: .424 / .437 / .498 (easy .604 / .812 / .917; hard .324 / .288 / .288).
  - Scale helps the easy and original files and does not help the hard file at a 512-token budget.
  - These are V1 recipes, so they do not measure the V2 recipe's scaling.

## 3. Failure modes and fixes found in V2

| ID | Finding | Root cause | Fix / status |
|---|---|---|---|
| Order bias (L-baseline) | 0 flips on the order-permutation slice for M0 and all 63 V2 runs | Architectural: parallel option layout with shared position ids and per-option boundary readout makes scores permutation-equivariant (V1 design, tested past the 128-token local window) | Not a V2 fix; a guard criterion in every ratchet |
| F9 | g1: in-distribution collapse (calib-dev .684–.692 vs .785; wide-K error .29–.31) | (1) lr 5e-5 / 3 epochs too low for 17M; (2) V1 base cut and labels flattened; (3) no KD | lr 1e-4 / 5–6 epochs (+5 pt); natural labels; KD from cross-fit 68M teachers (+2 pt) |
| F10 | V2 base had half of V1's intent sources (banking77 5,296 → 2,648; also clinc150, massive, cfpb, dbpedia14, go_emotions); 32% fewer items at 21–64 options; M0 better at small K too | `base_subset` deduplicated on (state, question, type) and ignored the options. V1 renders each intent row twice with different option counts, so one view was dropped | The dedupe key includes the option keys (`--legacy-dedupe` reproduces old data byte for byte). Fixed in g5; with CondaQA removed, this produced the first keep (calib-dev .776–.783) |
| F11 | Injection error swings .105–.553 across seeds of one recipe; recall on held-out question wordings .25–.92 | Each injection item trained with one question wording (V1's own), so generalising to unseen wordings is a seed lottery | **Not fixed.** All 4 training wordings per item (4,364 items) gave .032 / .093 in g8 (2 seeds), but 8 more seeds in g9 ranged .027–.807 (median about .18). With OOD 3k: .29 / .70. Lowers the median, not the seed variance |
| F12 | PAWS error bimodal across seeds at lr_encoder ≥ 2e-4 (.196–.480); failed seeds hedge (share of P(yes) in .2–.8: .48–.57 vs .16–.18), yes-rate stays about .50, error at chance | Optimisation lottery at higher lr on the 3k-item paraphrase task: the distinction is not learned in some seeds. Not a yes-prior collapse | **Not fixed.** lr 1e-4: 0 of 5 seeds fail (.181–.262). g9: lr 1.5e-4 gives .173–.331; lr 2e-4 + yes/no band penalty .5 gives .180–.457 (one seed still hedges, share .47) |
| Wide-K at K=128 | M1 .74–.79 vs M0 .79–.81 at K=128 | Extrapolation beyond the 64-option training schema | Open |
| Long input | Needle error about .60–.66 in all runs | 512-position render budget | Open; architectural (§6) |

Engineering failures during the campaign, all fixed:
- the kernel could hang silently (evaluator timeouts and a 4 h watchdog added);
- the default `train.jsonl` was loaded unconditionally (crashed one run in preflight);
- the latency bench defaulted to calib-holdout items (switched to calib-dev, to keep the holdout sealed).

## 4. Factorial discoveries (the levers)

Effects are main effects from 2^3, 2^(3−1) or 2^2 screens, or recipe means over seeds, against single-run floors (calib-dev .01, wide-K .036, injection .097 measured in g1; seed-measured floors in §5).

| Lever | Effect | Source |
|---|---|---|
| lr_encoder 5e-5 / 3 ep → 1e-4 / 5 ep | calib-dev +5 pt | g1 → g2 |
| KD from cross-fit 68M teachers (α .5, τ 2) | calib-dev +2 pt (.743 → .762) | g2 → g3 |
| F10 fix + CondaQA block removed | calib-dev to .776–.783; wide-K error −3.7 pt | g5 |
| Epochs 5 → 6 | g4: calib-dev +1.1 pt, wide-K error +2.6 pt; g5 (no aliasing): calib-dev −0.6 pt, wide-K +1.2 pt. Net about 0; inconsistent sign | g4, g5 |
| lr_encoder 1e-4 → 2e-4 (5 seeds each) | JevBench +3.7 pt (.418 → .455); wide-K error −0.9 pt (.129 → .120); CondaQA −5 pt; calib-dev +0.2 pt; OOD error +0.8 pt (.092 → .100); PAWS unstable (F12) | g6–g8 |
| lr_encoder 3e-4 (3 seeds) | Injection error .36–.76, PAWS .26–.47, calib-dev .746–.761: unstable, rejected | g7 |
| CondaQA train block (5.7k) on → off | calib-dev +2.3 pt, wide-K error −3.7 pt, JevBench +2.4 pt, CondaQA error +5.2 pt | g5 |
| CondaQA block of 2k (vs none) | Injection error +17 pt, PAWS +3.7 pt, CondaQA −8.5 pt (inflated by one bad baseline seed) | g6 |
| NOTA distractor rate .15 → 0 | Injection error +10.5 pt; other metrics within ±1 pt. Keep .15 | g4 |
| Noise views 2k → 0 | JevBench −2.2 pt, calib-dev −0.4 pt | g5 |
| Noise views 2k → 4k | Injection error +5 pt; other metrics within ±1 pt | g6 |
| Binary items (PAWS / applies) swapped for noise views | calib-dev +0.7 pt, within floor | g4 |
| Wide lists K 24–64 (3k items) | No effect on wide-K (−.007) or calib-dev (−.002) | g4 |
| Head-and-tail truncation | calib-dev −1.2 pt, wide-K error +4 pt | g2, g3 |
| Group consistency + margin terms | ±0 on calib-dev | g3 |
| All 4 injection wordings (k2) | g8: injection error .032 / .093 (2 seeds); g9: .027–.807 over 8 seeds. Median lower, variance unchanged. Displaces about 3.5k base items: wide-K error +1.7 pt (.120 → .137 at lr 2e-4) | g8, g9 |
| lr 1.5e-4 (k2, 4 seeds) | calib-dev .764, JevBench .438, wide-K .137, PAWS .173–.331 | g9 |
| Yes/no band penalty .5 at lr 2e-4 (k2, 4 seeds) | calib-dev .763, JevBench .435, PAWS .180–.457 (does not prevent hedging) | g9 |
| OOD 2k → 3k | OOD error −1.3 pt; destabilised injection together with all 4 wordings | g8 |

## 5. Judge mechanics (ratchet)

- **Candidates.** Every candidate trains from Step 0 and is compared on identical items with the baseline. A FAIL is committed with a `FAIL:` prefix and its weights are archived.
- **Baseline** (engineer decision, 2026-10-15).
  - M_{N−1} is represented by every seed run of its recipe: 5 runs for M1's recipe.
  - Gate 1: in each group-bootstrap resample (n=500), delta = metric(candidate) − mean over seeds of metric(seed), so nonlinear metrics stay exact.
  - JevBench: per-item candidate correctness minus the seeds' mean correctness, bootstrap n=2,000.
  - calib-dev bar = seed mean (.770).
- **Noise floor per slice**, measured from the baseline seeds: max(0.01, SD × √(1 + 1/S)), the spread of one new run around an S-seed mean.
  - Current floors: injection .21, CondaQA .113, PAWS .036, needle .026, wide-K .014, noise .011, OOD / applies / order .01.
- **PASS needs all of:**
  1. every pre-registered target slice improves beyond its floor, with the 95% CI upper bound below 0;
  2. no other Gate 1 slice is worse beyond its floor with the CI lower bound above 0;
  3. order flips = 0;
  4. JevBench: CI lower bound of Δaccuracy > −6.5 pt (a no-regression test; 231 items give a CI of about ±6.5 pt);
  5. calib-dev ≥ bar − floor;
  6. peak RSS < 400 MB;
  7. p50 / p95 latency ≤ baseline + max(10%, 50 ms) at 10% CPU.
- **Promotion.**
  - Among PASS candidates, the highest JevBench accuracy wins, then calib-dev.
  - Every run of the promoted recipe in that generation becomes the next baseline; if there is only one run, replicates are required first.
  - Evaluators are hash-locked (`research/IMMUTABLE.sha256`) and change only by engineer decision.
- **JevBench composite (not yet used by the ratchet).** JevBench v1.3 scores a system as a weighted geometric mean of four axes:
  - Intelligence: accuracy above the item-specific chance 1/K, tier-weighted easy .14 / standard .28 / judge .28 / hard .30;
  - Calibration;
  - Speed: log-scaled, best 0.1 s, 20 points per decade; self-hosted latency adjusted ×2 + 0.15 s;
  - Cost: log-scaled, best $0.001, 30 points per decade.
  - Default weights are 25 / 25 / 25 / 25, and a near-chance multiplier ((Intelligence / 50)², when Intelligence < 50) applies.
  - The ratchet uses raw accuracy in setting C only. V2 composite scores have not been computed, and **the scale of the "60-point" target (raw accuracy .60 vs composite 60) must be fixed before planning.**

## 6. Implications for scale-up (32M ≤ 100k items, 68M ≤ 170k items)

1. **Long context is the main obstacle to JevBench.** The hard file (48% of items) is capped by truncation at 512 positions, and V1 68M is no better than 17M there (.288 vs .324). Options:
   - raise `max_positions` to 2,048 / 4,096 with banded local attention + query-chunked global attention, so RSS stays under 400 MB (32M / 68M exceed it today on long items);
   - a length curriculum;
   - retrieve-then-decide in the server for over-budget inputs.
2. **Carry the V2 data fixes; re-verify the levers per tier.** The fixes to carry over:
   - the F10 dedupe;
   - natural labels;
   - KD;
   - no CondaQA block;
   - NOTA .15;
   - all 4 injection wordings;
   - lr ≤ 1.5e-4 pending g9.
   Larger encoders may tolerate a different lr: F12 is an optimisation instability, so re-measure it.
3. **Budget seeds from the start.** Run at least 3–5 seeds per recipe, use recipe means as baselines, and pre-register targets. Single-run selection gave winner's-curse bias at 17M (calib-dev SD .015; binary-slice SDs .03–.19).
4. **Binary (noul) slices are the unstable part.** Yes/no paraphrase (PAWS) and injection decide most promotions. Larger data budgets (100k / 170k) allow much bigger PAWS and injection blocks than the 3k / 1–4k used at 17M.
5. **Structural mechanisms are untried** (segment embeddings, injection head, shared-state mask, listwise loss). They are the next search space if data levers saturate.
6. **Wide-K > 64** needs either the training schema extended to 128 options or post-hoc temperature per K.

## 7. Final status of the 17M campaign (2026-10-15, GPU runs paused)
- **g9 (8 runs, data k2, 4 seeds per recipe): 0 keeps.**

  | recipe | calib-dev | JevBench | wide-K err | PAWS err | injection err |
  |---|---|---|---|---|---|
  | lr 1.5e-4 | .764 | .438 | .137 | .248 | .299 |
  | lr 2e-4 + band .5 | .763 | .435 | .137 | .273 | .157 |
  | baseline (M1 recipe, 5 seeds) | .770 | .418 | .129 | .216 | .216 |

  Every run failed its wide-K target. Further failures: one or two seeds on PAWS (+.09 to +.24), one on injection (+.59), one on CondaQA (+.23), one on OOD (+.024), one on calib-dev.
- **Totals.** 63 Step-0 runs (g1–g9), 2 keeps (g5), M1 = g5-h3-e6 still the best model. Four failed generations in a row (g6–g9).
- **Unresolved.** F11 (injection) and F12 (PAWS) seed instability on the yes/no slices; long-context truncation; wide-K beyond 64 options.
- **Learned about scale-up.** Yes/no-slice stability, not mean accuracy, decides promotion. Budget at least 4 seeds per recipe, and treat the yes/no blocks (PAWS, injection) as the first target of the larger data caps.
- **GPU.** About 28.5 of 30 h used on the current Kaggle account. No further runs on this account (engineer instruction); the quota resets 2026-10-17.
