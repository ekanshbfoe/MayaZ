# MayaZ V2 32M roadmap, rev. 1 (draft 2026-10-30, pending engineer approval)

Inputs:
- The 17M post-mortem: `doc/V2_17M_POSTMORTEM.md`.
- The 32M RSS bench: `doc/runs/v2rss32_bench.json`.
- The external research plan "MayaZ V2 32M: Architecture, Training and Serving Plan to Beat Laya", audited in Appendix A.
- The amendment that opened this phase: `doc/V2_17M_ROADMAP.md`, "17M closeout and 32M amendment".

## Mandate (engineer decisions 2026-10-30)

- **Target.** One JevBench public-231 reading of the final 32M candidate at **≥ .584** raw accuracy, setting C ("Self-run on JevBench public items, unofficial"). Stretch target .60.
- **No pivot.** 68M is out of scope for this roadmap. The 32M is pushed until it hits the target or reaches its ceiling, as defined in §8. No gate in this roadmap redirects the phase to another tier.
- **Forecast override.**
  - The research plan put the chance of reaching .584 at about 10%. That estimate is recorded here and is **not a decision input**: no step is skipped, shortened or gated on it.
  - What the target requires is tracked openly, as the tier arithmetic in §7 (about 135 of 231 correct).
  - The record still reports every reading as it lands.
- **Memory.** The attention graph rewrites, INT8 weights plus INT8 embeddings, and a dynamic RAM-aware token cap in the server are in scope (§2).
- **Training rules, unchanged from V2:**
  - Step-0 fresh starts only;
  - 4-seed recipe means for every judged recipe;
  - $0 budget; Kaggle compute only;
  - **100k-item soft limit**, overridable per generation by a recorded engineer decision as at 17M.
- **Data access.**
  - **A licence warning no longer blocks a source for private training.**
  - Every source's licence is still recorded in its data report, so provenance stays auditable.
  - Any checkpoint trained on a non-commercial or unverified source is flagged `releasable: false` in its record.
  - This reverses the 2026-10-15 exclusion of ANLI (CC BY-NC 4.0) for 32M training.
  - V2 stays private: private repo plus private Kaggle storage only. This is consistent with the standing rule that V2 never goes public.
- **Still binding, because these are measurement-integrity rules and not licence rules:**
  - nothing is ever trained on JevBench items, the sealed or diagnose halves, the Gate 1 suites, calib-dev / calib-holdout, proxy dev or the yes/no dev set;
  - nothing is ever trained on the gazelle93 pressure set (its author's condition);
  - the eval-only sets (AG News, SST-5, DAIR Emotion, ContractNLI) stay eval-only;
  - JevBench never selects;
  - the sealed halves stay sealed.

## 1. Protocol (carried from 17M, with the fixes the post-mortem asked for)

| Rule | 32M setting |
|---|---|
| Run unit | Step-0: fresh `ettin-encoder-32m` (revision `1b8ba064`) plus a fresh head. Never fine-tuned from a MayaZ checkpoint. |
| Judged recipe | 4 seeds (seeds 0–3, `head_seed` 0). Screening arms may use 2 seeds; they are labelled *screen* and can never be promoted. |
| Baseline | The first 4-seed 32M recipe (G1) becomes `research/v2-32m/best.json`. The 17M champion is a reference row only. |
| Promotion | Recipe mean beats the incumbent by ≥ 2 × SE on the selection score (SE = pooled seed SD / √4). Plus no-regression on Gate 1 slices (baseline-only floors) and calib-dev within floor. Plus the injection stability rule `G1_stability`: at most 1 collapse in 4 seeds, and the recipe mean not worse than the baseline-only floor. |
| Selection sets | calib-dev and proxy dev half A. Half B is read once per generation. JevBench runs each generation as the Gate 2 no-regression anchor only. |
| Holdout | calib-holdout is **spent**. A new sealed **holdout-32** is built in Phase 1.0 and read once, at freeze. |
| Pre-registration | Each generation commits its spec, predictions, a refuting pattern and a next-step partition **before** dispatch. Every clause must be resolvable above the noise of its family. This fixes G19-3 and G21-2, where branches were decided by 150-item families. |
| Audit | A Fable audit after Phase 0, after Phase 1 and after every generation. |
| Approval stops | Each generation dispatch; any GPU run over 3 h; every Kaggle dispatch; any change to the immutable evaluator hashes (diff shown first); Render deploy; anything public. |

## 2. Phase 0: memory-safe 32M serving (CPU only: Kaggle CPU notebooks; light local edits and tests only)

**Goal.** Bring the 32M's peak RSS at the 1,536-token sequence cap from **504–510 MB (fp32) and 444–453 MB (INT8)**, as measured in `v2rss32`, to ≤ 400 MB on the **server replay path**, with exact parity.

### 0.1 Chunked attention export (fixes R1 and R2 for MayaZ's architecture; see Appendix A, finding C1)
- MayaZ's attention is **not maskless at batch 1**.
  - *Global layers:* shared tokens see every token; option tokens see the shared tokens and their own option only (segment mask).
  - *Local layers:* the window is |Δ position id| ≤ 64. Because options share position ids, the band is not a band in sequence offset.
  - The two dense `[1, 1, L, L]` boolean masks are built in `src/mayaz/model/encoder.py:attention_masks`.
- **Implementation:** an export-only attention path (`Attention.forward_chunked`) for **every** layer.
  - Split the queries into chunks of `q_c` rows. For each chunk, build that chunk's mask rows `[q_c, L]` on the fly from `segment_ids` and `position_ids` (global: the segment rule; local: segment rule AND position window).
  - Compute `softmax(QcKᵀ/√d + mask) · V`, then concatenate.
  - No `[L, L]` tensor is ever materialised.
  - Peak score memory is 6 × q_c × L × 4 B: 4.7 MB at q_c = 128, L = 1,536, against about 57 MB per dense buffer.
  - Training keeps the current SDPA path, so the math is identical and only the export graph changes.
  - Static unroll over ⌈L_max / q_c⌉ chunks with `Slice` clamping, or an ONNX `Loop`. Benchmark both.
- **Tests first** (`mayaz-tdd`):
  - chunked vs dense logits atol 1e-5 at L ∈ {128, 549, 1,061, 1,536} and K ∈ {2, 20, 64};
  - permutation equivariance (M2.5) on the chunked path, past the 128-position local window;
  - an ONNX graph check that no node output has a static or dynamic shape `[*, *, L, L]`.
- Sweep q_c ∈ {64, 128, 256} for peak against latency.

### 0.2 Structure-aware local attention (latency, optional)
- For local layers, option-token queries only need the shared tokens within ±64 positions of the option start, plus their own option (≤ 48 tokens).
  - Only shared tokens near the end of the prefix fan out to all K option heads.
- A gather-based kernel over these index sets cuts local-layer FLOPs. The research plan's laya-apple analogue measured −25% at 1,024.
- **Kept only if** it is ≥ 15% faster at 1,536 tokens with parity as in 0.1. Otherwise 0.1 alone ships.
- **0.2b.** Shared-token query rows attend to every key with no mask, so they can go through ORT's CPU `MultiHeadAttention` flash path (v1.19+, disabled by any bias or mask; Appendix A.2). The option rows keep the masked chunked path. Measured, not assumed.

### 0.3 INT8 weights + INT8 embeddings
- Use the existing code: `quantize_int8` (MatMulNBits, 8-bit, block 32, accuracy_level 1, head fp32) and `quantize_embed8` (int8 rows plus per-row scales, standard ONNX ops; `src/mayaz/export/onnx.py`). No new op is needed.
- **Gate:** argmax agreement against fp32 PyTorch of at least 99% overall and per bucket, on 1,000 calib-dev items.
  - Known risk: V1-32M embed8 read 98.9% (INT8 alone 99.1%) and missed by 1 item.
  - Fallback ladder: block-wise embedding scales (block 32) instead of per-row; then exclude the first and last layers' MatMuls; then fp32 embeddings with INT8 MatMuls.
- Measure on the chunked graph from 0.1, since agreement can differ from the dense graph.

### 0.4 Allocator policy on the server replay path (closes 17M D6: replay peaked at 397–531 MB)
- A/B over 2,000 replayed requests, using the real length distribution plus 10% adversarial lengths:
  - **P1:** arena on, extend strategy `kSameAsRequested`, shrinkage every run, initializers outside the arena.
  - **P2:** arena off, `MALLOC_ARENA_MAX=2`, `malloc_trim(0)` after each request.
- Pick the policy with the lower VmHWM and no RSS drift (slope < 0.1 MB per 1,000 requests).
- Appendix A records which of these knobs the pinned ORT 1.23.2 Python binding exposes.

### 0.5 Memory model per artefact
- For each shipped artefact (fp32 / INT8 / INT8 + embed8, chunked), fit `peak(L) = base + a·L + b·L²` by least squares over 8 lengths {128, 256, 384, 549, 768, 1,061, 1,213, 1,536} on Kaggle CPU.
- Ship the coefficients in `models.json`, with the artefact's sha256.

### 0.6 Dynamic RAM-aware token cap (`server/app/memcap.py`, test first)
- **Detect the limit at start-up.**
  - Read cgroup v2 `memory.max` (own path from `/proc/self/cgroup`), cgroup v1 `memory.limit_in_bytes`, the `MAYAZ_MEM_LIMIT_MB` override and `/proc/meminfo`, and take the minimum.
  - If Render env vars are present and no limit is visible, default to 512 MB.
- **Compute the cap.**
  - `budget = 0.8 × limit − server_overhead`. The overhead is measured after a 128-token warm-up: RSS minus the model base.
  - Invert the shipped memory model to get `L_mem`.
  - `L_cap = min(L_mem, L_quality, L_latency, L_hard)`, rounded down to a multiple of 64.
  - `L_quality` is the longest length validated by the Phase 2 length probe.
  - `L_latency` comes from an optional `MAYAZ_MAX_LATENCY_S` and a shipped latency model. At 0.1 vCPU the 32M is about 30 s at 1,536 tokens, so this cap is a product decision.
- **Admission ladder, after rendering and before ONNX Runtime:**
  1. Serve.
  2. Truncate the state, keeping the head (the proven policy).
  3. If the options alone exceed `L_cap − min_state`, run the **existing** single-model tournament (`mayaz.model.tournament`) with a canonical, content-hash option order, so the result stays permutation-invariant. Verify that property by test.
  4. Return 413 with `{token_cap, tokens_rendered, limit_source}`.
  5. Return 503 + Retry-After when busy (single flight).
- **Watchdog.**
  - After each request, read VmRSS / VmHWM and cgroup `memory.current` / `memory.peak`.
  - If RSS exceeds 0.85 × limit after trimming, drain and exit for a restart.
  - Self-tune by tightening `a` / `b` when the observed peak exceeds the prediction by more than 10%. Never loosen.
- **Audit fields** in the response `meta` and in `X-MayaZ-Token-Cap` / `X-MayaZ-Action` headers.
- **Tests:** fake cgroup v1 / v2 / unlimited trees; inversion edge cases (b = 0, budget < base); each ladder branch; that 413 / 503 bodies carry no request text.

### 0.7 Phase 0 gate
- **Parity:** chunked fp32 vs dense fp32 max |Δlogit| < 1e-4 and 0 argmax flips on 2,000 proxy-dev items; INT8 + embed8 gate as in 0.3; 0 order flips.
- **Memory:** VmHWM ≤ 400 MB at 1,536 tokens on the **replay path** for the shipped artefact. The research plan predicts ≤ 330 MB (fp32 chunked) and about 225–280 MB (INT8 + embed8 chunked); predictions are replaced by measurements.
- **Soak:**
  - Kaggle CPU replay of 2,000 requests with `MAYAZ_MEM_LIMIT_MB=512` and a hard VmHWM assertion;
  - a short local container check: 200 requests, `--memory=512m --cpus=0.1`, at `nice` priority, which is light by construction;
  - a live Render check only after a deploy approval.
- Fable Phase 0 audit.
- **GPU cost: 0.**

## 3. Phase 1: data to about 100k items (Kaggle CPU for every build, Kaggle GPU for teachers)

### 1.0 holdout-32 (before anything else)
- About 1,500 items drawn from train-split pools that no 17M or 32M mix has used, matching calib-dev's type and bucket mix.
- Group-disjoint from every training block.
- sha256 recorded and sealed.
- Read exactly once, at freeze (§6).

### 1.1 Data mix
The base is `train_r9_nodrop` (57,388 items, the champion's data). Blocks are added toward the JevBench easy and original families, where the target gap sits (§7). Sizes are proposals for the first build. Each block passes `mayaz-dataset-validate` and `mayaz-contamination-check` (0 exact hits on every protected set; segment and near hits reported).

| Block | Target families | Items (first build) | Sources (train splits) |
|---|---|---|---|
| r9 base, incl. PAWS pairs, injection (2 wordings), needle, NOTA .15, noise, applies, OOD | all | 57.4k | as built |
| Intent / routing expansion | routing, intent, fast-decisions | +12k | Banking77, CLINC150, MASSIVE-en, HWU64, SNIPS, MTOP (ATIS dropped: paid LDC data, Appendix A.2) |
| Yes/no judgement | binary semantics, fast-decisions | +10k | BoolQ, WANLI, MNLI and ANLI binarised (entail vs not), balanced per template |
| Paraphrase minimal pairs | PAWS-type | +4k pairs | PAWS-Wiki train (the g19 builder), PAWS-X en |
| Adequacy / ordinal | adequacy, ordinal, policy | +8k | HelpSteer2 attributes, UltraFeedback ratings |
| Policy / eligibility | policy, eligibility | +4k | templated rule → case items from train-split text, DocNLI (SQuAD origin) |
| Extraction / multi-hop choice | extraction | +3k | MuSiQue answer-choice, TREC question type |
| Tool selection | routing | +2k | BFCL, API-Bank, ToolBench train subsets |
| **Total** | | **≈ 100k** | |

- CondaQA stays out. The 17M result was a −2.3 pt calib-dev cost and +17 pt injection error.
- **The selection score must be rebuilt for 32M (open decision D1).** Once the mix trains on routing / intent / ordinal blocks, the proxy's selection families stop measuring transfer (Fable B10, `FAMILY_TRAIN_BLOCK`).
  - Proposal: proxy-dev-32, rebuilt on Kaggle CPU with family items drawn from sources **outside** every training block.
  - The current proxy dev is kept for continuity, reported, and not used to select.
  - Gate: recipe-level split-half reliability ≥ 0.8, as Gate 0.4.

### 1.2 Teachers ($0, Kaggle T4)
1. **Laya as teacher on choice items.**
   - Laya 0.3.3, revision 7b928d8, with the fair-option adapter (`scripts/laya_predict.py`), run on **training items only**. It never sees protected items for teaching.
   - Per-family gate: a family takes Laya soft targets only if Laya's out-of-sample accuracy on that family's **training-pool held-out fold** beats the current target blend.
   - Target: `0.5·gold-anchored + 0.5·softmax(z_Laya / τ)`, with τ ∈ {1, 2} fixed by that same fold.
   - Estimate: 1–1.5 T4-hours, under one approval.
2. **Yes/no.**
   - Re-use the dual-teacher OOF logits (DeBERTa, Qwen2.5-14B-AWQ).
   - Kev-4B with a per-template logit adjustment that brings its PAWS yes-rate from .635 to .50 (fit on a training-pool fold, not on calib-dev).
   - Keep soft targets only where the corrected Kev and the DeBERTa OOF agree on the argmax; otherwise smoothed gold.
3. **The V1 cross-fit 68M teachers stay** on the V1 base (KD +2 pt at 17M). Re-run them only on new base items where they exist.
4. **Ensemble filter:** drop the KD term where teacher entropy is above the 90th percentile, or where teachers disagree with gold at p > .8.

### 1.3 Phase 1 gate
- Data report, contamination scan and licence-provenance table, with the `releasable` flag per block.
- holdout-32 sealed.
- proxy-dev-32 reliability.
- Fable Phase 1 audit.
- **GPU cost:** about 1.5–3 T4-h for teachers. The data builds run on Kaggle CPU.

## 4. Phase 2: generations (4 seeds each, judged on recipe means)

**Compute.**
- Estimate: the 32M runs at about 2.0–2.5× the 17M's per-item wall time. One 4-seed generation at 100k × 6 epochs is about 3–5 h on 2×T4, so every generation hits the "over 3 h" approval stop.
- Quota: 30 GPU-h per week (17.6 h used this week; reset 2026-10-31), so about 4–6 generations a week at most.
- Kaggle sessions stop at 12 h; one kernel is one generation.

**Generation 0: the length probe (0 GPU).** Evaluate each new model at serving lengths 512 / 1,024 / 1,536 on the long-state families. Ettin was mid-trained to 8k with RoPE θ 160k. This sets `L_quality`. It is repeated for every promoted recipe.

| Gen | One change | Arms | Aim / pre-registered prediction class |
|---|---|---|---|
| **G1** | Transplant the 17M champion recipe (r9, 6 epochs, the 17M's auxiliary terms) to 32M; lr screen | Screen: 2 seeds × lr {5e-5, 8e-5, 1.2e-4}. Then the winner × 4 seeds. | Sets the 32M baseline. Reads the scale step (17M → 32M) on calib-dev, proxy E/O families and the calib-dev ceiling (.76 at 17M). |
| **G2** | 100k mix (§1.1) vs r9 | 2 recipes × 4 seeds | Data scaling slope at 32M (57k vs 100k). E/O-family proxy gain. |
| **G3** | KD teachers (§1.2) on the G2 winner | teachers on / off × 4 seeds | Choice-family gain from Laya targets; yes/no calibration (PAWS yes-rate .50 ± .03). |
| **G4** | Stability: segment embeddings + an auxiliary injection BCE head | 1 recipe × 4 seeds (+ EMA 0.999 as a 2×2 if the quota allows) | F11: 0 of 4 seeds with an injection-AUROC drop > .05; the recipe-mean lift from fewer collapses. |
| **G5** | Target sharpening (teacher-half T 0.5) + confidence-regularised KD | 1–2 recipes × 4 seeds | E/O families (easy items need confident targets). |
| **G6** | Epochs 6 vs 4 at 100k | 1 recipe × 4 seeds | Settles the epoch budget at 32M. At 17M, 4 epochs **under-trained** (g18); the research plan's reading of g18 as "fatigue: 4 is enough" is wrong (Appendix A, C6). |
| **G7** | Length curriculum (last epoch at 1,024 positions), affordable after Phase 0 | 1 recipe × 4 seeds | Hard-file and long-state families; only if the Gen-0 probe slope is ≥ 0. |
| **G8+** | The ceiling ladder (§8): shared-state mask; 128-option schema extension; per-K temperature; listwise re-test at 32M; data-cap override above 100k (engineer decision); bilevel autoresearch mechanisms | as pre-registered | Run until the stop rule in §8 fires. |

- **Order rule.** Each generation adds **one** change on top of the incumbent, unless the amendment states a factorial design and its aliasing.
- **Re-ordering** after a result is allowed only through the pre-registered next-step partition.

## 5. Evaluation stack per generation (unchanged tools, frozen hashes)

- **Gate 1:** the nine suites (`ratchet.py`), with baseline-only floors reported beside the pooled floors.
- **Gate 2:** JevBench public-231, setting C, as the no-regression anchor (repaired rule: the recipe mean no more than 3.0 pt below the best-ever mean, and the item-CI lower bound above −6.5 pt). **Never used to select.**
- **Selection:** calib-dev; proxy-dev-32 half A (D1); yes/no dev.
- **Reported, not selected on:** the diagnose halves (PAWS, CondaQA, prompt-injections, fast-decisions), the pressure set (aggregates only, credited to gazelle93), ContractNLI.
- **RSS:** the replay path with the Phase 0 artefact, plus the JevBench path.
- **Ledger:** `mayaz-experiment-tracker`, one row per run (config, commit, data sha, metrics, verdict).

## 6. Phase 3: freeze and the single target reading

1. **Final candidate, by a rule fixed before G1's dispatch:**
   - the greedy soup of the final recipe's seeds, if the soup's selection score is ≥ the best seed's;
   - otherwise the seed with the highest calib-dev among those passing every Gate 1 floor, with injection error as the tiebreak (the 17M precedent).
2. Refit temperatures on calib-dev ONNX logits (`mayaz-calibration-fit`).
3. Export: chunked graph, INT8 + embed8, parity gates (`mayaz-onnx-int8-export`).
4. RSS and latency on the replay path under 512 MB / 0.1 vCPU.
5. **Open holdout-32 once.**
6. **Read JevBench once for the target**, reported with the recipe's 4-seed mean and its 95% CI. Victory if the reading is ≥ .584.
7. Deploy only after approval (`mayaz-lean-deploy`). The checkpoint's `releasable` flag is carried into every record.

## 7. Target arithmetic (tracked every generation; JevBench file sizes 48 / 72 / 111)

Reaching .584 takes 135 of 231 correct.

| Hard accuracy | Hard correct | Easy + original needed (of 120) | Required E+O accuracy |
|---|---|---|---|
| .261 (17M today) | 29 | 106 | .883 |
| .30 | 33 | 102 | .850 |
| .35 (Laya) | 39 | 96 | .800 |

- 17M champion today: easy .729, original .417, so E+O is 65 of 120 (.542). Laya: E+O .800.
- Each generation's record carries the per-file anchor readings, so the distance to this table is visible. This is reported only, never selected on.

## 8. The 32M ceiling (stop rule, fixed now)

The phase ends at victory (§6). Otherwise it ends only when **all** of the following hold:
1. Every ladder mechanism has been run as a 4-seed recipe: G1–G7, shared-state mask, 128-option schema, per-K temperature, listwise at 32M, length curriculum, and at least one engineer-approved data-cap step above 100k.
2. The last **3 consecutive** generations failed to beat the incumbent by ≥ 2 SE on the selection score.
3. The bilevel outer loop (`mayaz-bilevel-autoresearch`) has had 3 consecutive mechanisms fail to improve search efficiency.

At that point the 32M is frozen as in §6 and the result is reported. What follows is the engineer's decision, outside this roadmap.

## 9. Skills and tooling map

| Step | Skill / tool |
|---|---|
| Every code change | `mayaz-tdd` (tests first) |
| 0.1–0.3, 6.3 | `mayaz-onnx-int8-export` |
| 0.4–0.7, 6.7 | `mayaz-lean-deploy` |
| 1.0–1.1 | `mayaz-dataset-validate`, `mayaz-contamination-check`, Kaggle CPU kernels |
| 1.2 | Kaggle T4 kernels, `scripts/laya_predict.py` |
| Every generation | `kaggle_stage_v2gen.py` / `run_v2gen.py` (with heartbeat), `mayaz-job-monitor`, `mayaz-eval-gate`, `mayaz-experiment-tracker`, the Fable audit gate |
| G8+ | `mayaz-autoresearch`, `mayaz-bilevel-autoresearch` |
| 6.2 | `mayaz-calibration-fit` |

## 10. Open decisions for the engineer

- **D1:** the selection score for 32M. Proposal: proxy-dev-32, built from sources outside every training block (§1.1).
- **D2:** the final-candidate rule (§6.1). It must be fixed before G1 is dispatched.
- **D3:** the latency cap. At 0.1 vCPU a 1,536-token 32M request is estimated at about 30 s. Should `MAYAZ_MAX_LATENCY_S` be set, and to what value?
- **D4:** whether training the 32M at 1,024 positions (G7) needs its own budget override, since GPU time roughly doubles.

## Appendix A: audit of the research plan

### A.1 Code-level findings (verified against this repo)

| # | Plan claim | Finding | Effect on this roadmap |
|---|---|---|---|
| C1 | R1: "at batch 1 there is no padding, so global layers need no mask at all" | **Wrong for MayaZ.** Global layers carry a segment mask: options are invisible to each other and shared tokens see everything (`encoder.py:attention_masks`). | 0.1 keeps query chunking but builds each chunk's mask rows on the fly. Memory saving is preserved; no `[L, L]` tensor. |
| C2 | R2: banded attention via sequence-offset blocks of 64 and a 192-wide K/V slab | **Wrong for MayaZ.** The local window is in **position ids**, which are shared across options (the parallel layout), so it is not a band in sequence offset. A shared token near the end of the prefix sees the start of every option. | 0.1 chunks local layers too (exact). 0.2 is a structure-aware gather, kept only if it measures faster. |
| C3 | R4: INT8 embeddings need `GatherBlockQuantized` or a manual Gather + Mul | Already implemented: `quantize_embed8` uses standard ops with per-row scales. V1-32M embed8 read **98.9%** against fp32 on 1,000 items (INT8 alone 99.1%), missing the 99% gate by 1 item. | 0.3 re-gates on the chunked graph, with a fallback ladder. |
| C4 | Option-tournament chunking as new serving logic | Already in the server: `mayaz.model.tournament` runs for K above the direct maximum (`schemas.py` allows up to 256 options). | 0.6 re-uses it; it adds the canonical order and a test. |
| C5 | The predicted-RSS table assumes the HF ModernBERT export | MayaZ exports its own encoder (SDPA with boolean masks). The plan's coefficients are anchored on our bench, so they remain usable as predictions. | 0.5 measures the real coefficients. |
| C6 | "Epochs: 4 instead of 6 … your fatigue result says extra epochs did not help" | **Misread.** g18 falsified fatigue **and** found 4 epochs under-trained: PAWS .254 → .324, calib-dev .748. | 6 epochs stays the default; G6 tests 4 vs 6 at 32M. |
| C7 | G1 kill gate: "fail → move to 68M" | Removed by the mandate (no pivot). | G1 sets the baseline only. |
| C8 | Uses calib-holdout / sealed sets "only at freeze" | calib-holdout is **spent** (17M close). | A new holdout-32 (1.0). |
| C9 | The selection score is proxy dev | Proxy selection families become in-distribution once routing / intent / ordinal blocks are trained (Fable B10). | D1: proxy-dev-32. |
| C10 | Compute "about 10 h/week" | The Kaggle quota is 30 GPU-h per week (`get_accelerator_quota`, 2026-10-30). | §4. |

### A.2 External claims

Verified by an independent audit on 2026-10-30. ONNX Runtime claims were checked against the v1.23.2 source and the project venv (onnxruntime 1.23.2). Licences were taken from each source's official card or repository.

| Claim | Verdict | Evidence / correction |
|---|---|---|
| Ettin GLUE 79.2 / 83.5 / 87.2; MNLI 79.5 / 83.4 / 87.0 | VERIFIED | arXiv 2507.11412v2, Tables 3 and 7 |
| Parameter split: 32M = 31.9 / 19.3 / 12.5M; 17M non-embedding 3.9M; 68M non-embedding 42.4M | VERIFIED (cited table wrong) | Table **11**, not Table 10 |
| Mid-training to 8k tokens, RoPE θ 160k; ettin-encoder-32m config (10 layers / 384 / 6 heads / FFN 576 / window 128 / global every 3) | VERIFIED | §3.3, Table 12, HF config.json |
| Ettin reranker lr / batch per size (2.4e-4 @ 1,024; 1.2e-4 @ 512; 3e-5 @ 256), NDCG@10 .5576 → .5779 | VERIFIED | HF blog "ettin-reranker". Batches are global, and the task is reranking, so G1 still screens lr. |
| `GatherBlockQuantized` 8-bit CPU kernel | VERIFIED (it exists) | Block size a power of 2 and ≥ 16, fp32/fp16 scales. An alternative to `quantize_embed8` in the 0.3 fallback ladder. |
| CPU `MultiHeadAttention` flash path | VERIFIED: present since v1.19.0 | **Any `attention_bias` or `key_padding_mask` disables it.** MayaZ needs a segment mask (C1), so flash MHA cannot replace chunking. Shared-token queries see every key with no mask, so an MHA node on the shared-query rows can use it: optional 0.2b. |
| CPU `GroupQueryAttention` flash path with `local_window_size` | **WRONG** for 1.23.2 | No CPU flash GQA. It computes the full S×T scores, then masks, and it is causal-only, so it cannot give a bidirectional band. Not used. |
| Python access to `OrtArenaCfg`, `arena_extend_strategy`, arena shrinkage, `use_device_allocator_for_initializers` | VERIFIED | Bound in 1.23.2 and tested locally. 0.4 policy P1 is implementable. |
| Laya: Apache-2.0, 421M, ModernBERT-large, 512 tokens (typed-decisions 1,024) | VERIFIED | HF card. No training corpus is named, and no clause restricts distillation or use as a teacher. |
| Render free: 0.1 CPU / 512 MB, 15 min spin-down, about 1 min spin-up | VERIFIED | render.com/docs/compute-plans and /free. The plan's third-party claim that "the exact share is unpublished" is wrong. |

**Data-source provenance (recorded per the mandate; not blocking).**

| Licence | Sources |
|---|---|
| CC BY 4.0 | Banking77, MASSIVE, HWU64, MuSiQue, HelpSteer2 |
| CC BY 3.0 | CLINC150 |
| CC0 | SNIPS |
| BSD-3 | DocNLI |
| Apache-2.0 | ToolBench (repo licence; built from RapidAPI data), BFCL |
| MIT | API-Bank, UltraFeedback |
| ShareAlike | BoolQ (CC BY-SA 3.0), MTOP (CC BY-SA 4.0) |
| Mixed | MNLI (cc-by-3.0 / cc-by-sa-3.0 / mit / other) |
| Non-commercial | ANLI (CC BY-NC 4.0) → `releasable: false` |
| Unstated | TREC → `releasable: false` |

**ATIS is dropped, for a non-licence reason.** It is distributed only through the paid LDC catalogue (LDC93S5), so it cannot be obtained under the **$0 budget** rule. SNIPS, MTOP and HWU64 cover the same slot-intent family.
