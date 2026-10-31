# MayaZ V2 32M roadmap, rev. 4 (draft 2026-10-30, pending engineer approval: nothing is built, queued or dispatched before it)

Rev. 2 (engineer corrections 2026-10-30): Laya is removed as a teacher in favour of 14B–32B+ open LLM teachers (§1.2), and the fixed G1–G7 schedule is replaced by the agile one-generation loop (§4).

Rev. 3 (engineer resolutions 2026-10-30):
- D1–D6 are resolved (§10).
- Chat-bias-free logit extraction for the teachers (§1.2).
- The asynchronous TPU teacher pipeline (§1.4).
- An execution order for after approval (§11).

Rev. 4 (engineer requirements 2026-10-30):
- The TPU worker is persistent and remotely commandable: version-gated polling of a private control dataset; teachers, tasks and side-project jobs are commands.
- It handles the 9-hour session limit itself: per-shard uploads, a self-timed drain at 8.0 h, a backstop at 8.75 h, and two-slug re-queueing.
- D2 is confirmed; the token is already in place; other projects' reservations do not block.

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
| Baseline | The first 4-seed 32M recipe (§4.2) becomes `research/v2-32m/best.json`. The 17M champion is a reference row only. |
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
  - `L_cap = min(L_mem, L_quality, L_hard)`, rounded down to a multiple of 64.
  - `L_quality` is the longest length validated by the Phase 2 length probe.
  - **No latency cap (D3).** Requests are never throttled or shortened for time. Latency (about 30 s estimated at 1,536 tokens on 0.1 vCPU) is measured and reported only.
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
| Intent / routing expansion | routing, intent, fast-decisions | +12k | Banking77, CLINC150, MASSIVE-en, MTOP (ATIS dropped: paid LDC data, Appendix A.2; ~~HWU64, SNIPS~~ reserved, amendment below) |
| Yes/no judgement | binary semantics, fast-decisions | +10k | BoolQ, WANLI, MNLI and ANLI binarised (entail vs not), balanced per template |
| Paraphrase minimal pairs | PAWS-type | +4k pairs | PAWS-Wiki train (the g19 builder), PAWS-X en |
| Adequacy / ordinal | adequacy, ordinal, policy | +8k | HelpSteer2 attributes (~~UltraFeedback ratings~~ reserved) |
| Policy / eligibility | policy, eligibility | +4k | templated rule → case items from train-split text (~~DocNLI SQuAD origin~~ reserved) |
| Extraction / multi-hop choice | extraction | +3k | MuSiQue answer-choice, TREC question type |
| Tool selection | routing | +2k | BFCL, ToolBench train subsets (~~API-Bank~~ reserved) |
| **Total** | | **≈ 100k** | |

- CondaQA stays out. The 17M result was a −2.3 pt calib-dev cost and +17 pt injection error.
- **The selection score is rebuilt for 32M (D1, approved).** Once the mix trains on routing / intent / ordinal blocks, the proxy's selection families stop measuring transfer (Fable B10, `FAMILY_TRAIN_BLOCK`).
  - Proposal: proxy-dev-32, rebuilt on Kaggle CPU with family items drawn from sources **outside** every training block.
  - The current proxy dev is kept for continuity, reported, and not used to select.
  - Gate: recipe-level split-half reliability ≥ 0.8, as Gate 0.4.

**Amendment 2026-10-30 (engineer adopted Fable audit G32-1 finding G2): reserved sources.** proxy-dev-32 (built, `research/v2-32m/proxy_dev_32.json`) draws from HWU64, SNIPS, API-Bank, SQuAD, StrategyQA, UltraFeedback, Yelp, RTE, SciTail and 2WikiMultihopQA. These sources are reserved for evaluation in **every split**: no 32M mix block and no teacher may train on them. DocNLI's SQuAD-origin rows are struck with SQuAD, so DocNLI leaves the mix entirely. The blocks above are corrected (struck sources marked); the item targets stand and are met from the remaining sources. Enforcement is in code: `mayaz.data.sources.RESERVED_SOURCES`, refused by `check_trainable` (every training path, including `run_v2_candidates.run_one`) and `check_teacher_trainable`, with a test that every proxy-dev-32 source is in the list. Every 32M mix also runs `scan_train_overlap.py --extra data/mayaz_v2_32m/proxy_dev_32_{A,B}.jsonl` on the Kaggle CPU scan, counts in its data report. Yelp (non-commercial), RTE (research use) and SNIPS (unverified) are evaluation-only and never enter `releasable` arithmetic.

### 1.2 Teachers: large open-weight LLMs on Kaggle ($0)

**Engineer decision 2026-10-30: Laya is not a teacher.** Distilling the model we are trying to beat caps the student at Laya's own errors. Laya stays the comparison baseline only. The teachers are general LLMs of 14B–32B+ parameters, scored for **soft targets** (full probability distributions over options, i.e. the "dark knowledge"), on **training items only**.

**Approved line-up (D5): Qwen, Mistral, Phi.** All exist on Hugging Face (checked 2026-10-30).
- **On the TPU (§1.4)** each runs in **bf16 at full precision**: Qwen3-32B about 65 GB, Mistral-Small-3.2-24B about 48 GB, Phi-4 about 29 GB, against 128 GB of HBM.
- **The T4 fallback** runs the 4-bit quantisations listed below (2 × 15 GB, fp16, no bf16).

| Rank | Model | Params | Licence | Kaggle fit | Role |
|---|---|---|---|---|---|
| 1 | **Qwen3-32B-AWQ** (`Qwen/Qwen3-32B-AWQ`), non-thinking mode | 32.8B dense, 4-bit | Apache-2.0 | about 19 GB of weights; vLLM tensor-parallel 2 over both T4s | Primary teacher: choice, score, noul |
| 2 | **Qwen2.5-32B-Instruct-AWQ** | 32.8B dense, 4-bit | Apache-2.0 | same fit; same vLLM + AWQ + T4 stack as the Phase 1b Qwen2.5-14B-AWQ run that worked | Fallback for #1 if Qwen3 AWQ fails on Turing (sm75) |
| 3 | **Mistral-Small-3.2-24B-Instruct** (AWQ / GPTQ community quant) | 24.0B dense | Apache-2.0 | about 14 GB of 4-bit weights; tensor-parallel 2 for KV headroom | Second family for the ensemble: errors less correlated with Qwen's |
| 4 | **Phi-4** | 14.7B dense | MIT | one T4 at 4-bit, or both at fp16 | Throughput option; a third ensemble member if the quota allows |
| — | 70B class (Llama-3.3-70B, Qwen2.5-72B) | 70–73B | Llama licence / Qwen licence | **Does not fit 2×T4** (about 40 GB at 4-bit). Possible on the Kaggle TPU v5e-8 (126 GiB HBM, 20 TPU-h/week, separate from the GPU quota) at int8, but that needs a JAX / vLLM-TPU port. | Optional spike T-70 after the 32B teachers are measured; not on the critical path |
| — | The yes/no specialist DeBERTa (Phase 1b, 5-fold OOF) | 0.4B | MIT | existing logits | Kept on WANLI / PAWS / BoolQ, where a task-trained NLI cross-encoder beats prompted LLMs; Kev-4B's yes-bias is the lesson |

**Free APIs are not a primary source.**
- Soft targets need log-probabilities over the option ids. Free tiers often return none, or only top-k.
- Their daily request caps sit far below the 100k–200k scorings needed.
- Several providers' terms restrict using outputs to train other models, and outputs from them cannot be reproduced.
- Use: at most an optional cross-check on a few hundred items, after the provider's terms are read and recorded.

**Logit extraction that bypasses chat bias (D5). Every rule is mandatory; prefill only, nothing is generated.**
1. **No chat persona.**
   - Items are scored as a **raw completion**: no system prompt and no assistant-turn framing. The prompt is the state, the question and the options, ending in `Answer: (` so that the next token is the option letter.
   - The chat-template variant (with Qwen3's `enable_thinking=False`) is scored only as a pilot comparison. It is adopted for a teacher only if it passes the gate below **and** beats the raw variant on the fold.
2. **Restricted readout.**
   - The soft target is the softmax over the logits of exactly the K option-letter tokens, renormalised; all other vocabulary is ignored.
   - Each tokenizer is checked so that every letter is a single token in this context: `A` after `(`.
   - choice / score items use K ≤ 26. Items with K > 26 keep their current targets (V1 KD / gold).
3. **Content-free calibration** (Zhao et al. 2021, *Calibrate Before Use*).
   - Per teacher × template × K, the letter prior is measured on content-free inputs: the same template with "N/A" state and options.
   - That log-prior is subtracted from every item's letter logits. This removes letter and label bias that permutation alone leaves.
4. **Permutation averaging.**
   - K ≤ 4: all K cyclic shifts.
   - K ≥ 5: 4 cyclic shifts at offsets 0, ⌊K/4⌋, ⌊K/2⌋ and ⌊3K/4⌋.
   - Each shift's letter logits are mapped back to option identities, and the debiased log-probabilities are averaged per option.
   - Every option therefore sits in several letter positions, cancelling position preference. The flip rate (argmax change across shifts) is recorded per family.
5. **Yes/no polarity flip.** noul is scored with a standard and a negated question, `z = (z_std − z_neg) / 2`, so a model that likes "yes" cancels itself. Content-free calibration is applied on top.
6. **Verification on the pilot:**
   - order-flip rate ≤ 10% after averaging;
   - |yes-rate − gold| ≤ .05;
   - letter-prior residual (content-free inputs, after calibration) within ±.02 of uniform.

   A teacher that fails any of these does not feed that family.

**Backend consistency.** One teacher's targets for one family come from **one backend**: TPU bf16 *or* T4 4-bit, never mixed. If a family must be split across backends, a 500-item cross-backend agreement check (argmax ≥ 97%, mean |Δp| ≤ .03) must pass first, and both readings are recorded.

**Teacher gate, per family and pre-registered (the Phase 1 lessons).** Each teacher is scored on a **training-pool held-out fold** with gold labels (never calib-dev, proxy or any protected set). A teacher, or the ensemble, feeds a family only if **all** of these hold:
1. Its fold accuracy is ≥ the current target's argmax accuracy + 5 pt. The current target is the gold-smoothed / V1-KD blend.
2. ECE ≤ .05 after one temperature τ is fitted on the same fold.
3. For noul: |yes-rate − gold yes-rate| ≤ .05.
4. Its order-flip rate is ≤ 10%.

A family that fails keeps its current targets. Results go in `doc/runs/teachers_32m.json`.

**Target.**
- `t = 0.5 · gold-smoothed + 0.5 · softmax(z_ens / τ)`, with the gold margin kept, as the 17M KD rule.
- `z_ens` is the mean of the passing teachers' debiased logits.
- The KD term is dropped where the ensemble disagrees with gold at p > .8 (likely label noise), or where its entropy is above the 90th percentile.

**Cost.** These are estimates; the pilot replaces them.
- The workload is the new about 43k items plus the r9 items whose family passes the gate. With two orders, at most about 200k scorings of about 400 prompt tokens, so 40–80M prefill tokens.
- A dense 32B on 2×T4 is estimated at a few hundred to about 1,000 prefill tokens/s. That makes the full run **about 15–60 GPU-h for the primary teacher alone**, which is 1–2 weeks of quota.
- Permutation averaging makes it 4 shifts for most items, so the workload is up to 4× the two-order figure above. **This is why teacher extraction moves to the TPU (§1.4).**
- The order is: **(a)** a pilot of 1,000 fold items × each teacher, measuring tokens/s and running the gate; **(b)** a full run only for families that pass; **(c)** resumable shards.

**Kept as before:**
- The V1 cross-fit 68M teachers stay on the V1 base (KD +2 pt at 17M).
- The disclosure note from Phase 1b: teacher LLMs were pretrained on web data that may include public benchmark items. Teachers only ever see training items, and JevBench never selects.

### 1.4 Asynchronous TPU teacher pipeline: a persistent, remotely controlled worker (D6)

**Why.** On 2×T4 the full teacher extraction is 15–60 GPU-h *before* permutation averaging, which would take generation quota for weeks. Per the engineer's logs from earlier runs (2026-10-30), Kaggle TPU sessions are **v5e-8**: 126 GiB HBM over 8 chips, 377 GB host RAM. The 32B teachers run in bf16 sharded across all 8 chips, since no single 16 GB chip holds one. The worker requests `machine_shape` `TpuV5E8` (undocumented in the client; the engineer's earlier runs show it provisions v5e-8), and it has its **own quota** of 20 TPU-h per week. The roughly 4× speed-up over 2×T4 is an expectation; the worker measures it on its first session.

**Engineer requirements (2026-10-30):**
- the worker is persistent and remotely commandable, and never exits just because it has no work;
- it handles Kaggle's hard 9-hour TPU session limit itself (save, exit cleanly, re-queue);
- a new teacher model, or a different task, is a *command*, not a code change or a queue restart;
- side projects may be routed to the same TPU session;
- the other projects' TPU reservations do not block this pipeline.

#### 1.4.1 Components

| Component | Kind | Writer | Content |
|---|---|---|---|
| `mayaz-tpu-control` | private Kaggle dataset | **engineer only** (or the local router acting for the engineer) | `control.json`: the command queue and settings (§1.4.2) |
| `mayaz-tpu-status` | private Kaggle dataset | the running worker | `status.json` heartbeat, the done-ledger, session log |
| `mayaz-tpu-results-<project>` | private Kaggle dataset per project | the running worker | job outputs: shards, `.done` records, reports |
| `kaggle/tpu_worker/worker.py` | **two** private TPU v5e-8 notebook slugs, `mayaz-tpu-worker-a` and `-b`, same code | — | the worker. Two slugs let a session queue its successor without pushing over itself. |
| `scripts/tpu_router.py` | local, light | engineer | edits `control.json`, publishes a new control version, fetches results (crafted page tokens), merges and validates shards |

**Credentials.** The engineer's Kaggle API token is already available to the notebook environment (engineer, 2026-10-30), so no new Secret is needed. The worker reads it at start-up and fails fast with a clear status if it is missing.

#### 1.4.2 Remote command interface (`control.json`)

```json
{"control_version": 7,
 "settings": {"poll_s": 60, "status_every_s": 300, "session_budget_h": 8.5, "drain_margin_min": 30,
              "idle_policy": "persist", "idle_timeout_min": null, "requeue": "always",
              "max_tpu_h_per_week": null},
 "commands": [
  {"id": "mz-cache-qwen3-32b", "project": "mayaz", "type": "cache_model",
   "model": "Qwen/Qwen3-32B", "revision": "<sha>", "dtype": "bf16"},
  {"id": "mz-pilot-qwen3", "project": "mayaz", "type": "teacher_extract",
   "model": "Qwen/Qwen3-32B", "revision": "<sha>", "dtype": "bf16", "template": "raw_v1",
   "shifts": "cyclic4", "content_free_calibration": true, "items": "mayaz-teacher32-work/pilot.jsonl",
   "items_sha256": "<sha>", "shard_items": 2000, "priority": 10},
  {"id": "side-jumbo-render-03", "project": "jumbo", "type": "run_script",
   "code_dataset": "oceanhave/<side-project-code>", "code_sha256": "<sha>", "entrypoint": "run.py",
   "max_minutes": 120, "priority": 5},
  {"id": "ctl-stop-1", "type": "stop", "after": "current_job"}
 ]}
```

**Command types:**

| Type | What it does |
|---|---|
| `cache_model` | Fetch weights to the session's local disk at a pinned revision. Implementation change (2026-10-30): no cache dataset, because re-uploading about 65 GB of bf16 weights would cost a large part of a session, while a Hugging Face download takes minutes. |
| `teacher_extract` | The §1.2 extraction. Model, revision, dtype, template and shift set are all parameters, so **changing the teacher is a new command**. |
| `bench` | Throughput / parity benchmark for a model. |
| `run_script` | A side-project job: code from a pinned dataset, checked by sha256 before it runs. |
| `set` | Change settings live. |
| `cancel <id>` | Cancel a pending or running job. |
| `stop` | End the session cleanly, now or after the current job; no re-queue unless stated. |

**Semantics:**
- **Version-gated polling.** Every `poll_s` the worker reads only the control dataset's version metadata through the API. It downloads `control.json` only when the version changes, with exponential back-off on API errors (60 s → 10 min).
- A new version is applied at the next **job boundary**. `cancel`, `stop` and `set` also apply at the next **shard boundary**.
- **Remote changes reach a running session within about `poll_s` plus Kaggle's dataset-publish delay**, typically minutes. This is a command channel, not an interactive shell.
- **Exactly-once per command id.** The done-ledger in `mayaz-tpu-status` lists finished ids and per-shard progress. Any worker session, including a re-queued one, skips done ids and resumes partial jobs at the last shard.
- **Priority order.** Jobs run by `priority`, then by `id`. One job runs at a time, because the 128 GB of HBM holds one 32B teacher plus activations.

**Isolation and guards:**
- Each project runs in its own subprocess, with its own working directory (`/kaggle/temp/<project>`) and its own results dataset.
- `run_script` jobs receive no MayaZ paths or data.
- MayaZ `teacher_extract` jobs refuse any item id found in the protected-set index (JevBench, the sealed / diagnose halves, the Gate 1 suites, calib-dev / holdouts, proxy dev, yes/no dev, pressure).
- Code and item files run only if their sha256 matches the command.
- The control dataset is private and writable only by the engineer's account, so a command's authenticity rests on Kaggle's ACL.

#### 1.4.3 Persistent loop and idle behaviour

```
start -> bring-up (TPU self-test, stack install, 50-item TPU vs CPU-fp32 parity) -> lease check
loop:
    poll control (version-gated); apply settings
    if a runnable job exists: run it shard by shard (save after every shard, upload after every shard)
    else: idle (sleep poll_s); idle_policy "persist" never exits for lack of work
    every status_every_s: publish status.json (uptime, job, shard, items/s, HBM, last poll, next drain time)
    if uptime >= session_budget_h - drain_margin_min: drain (1.4.4)
```

- **Lease.** On start, the worker reads `status.json`. If another worker's heartbeat is younger than 10 minutes, it waits until the lease is stale, so two sessions never run jobs at once.
- **Hard idle limit: 90 minutes** (engineer 2026-10-30). Kaggle cuts a TPU session after about 2 h of unused chips, and idling risks the account. If no job (a TPU-using command) has run for 90 minutes, counting bring-up and the wait for the lock, the worker saves, exits and re-queues. `idle_timeout_min` can lower the cap, never raise it, and `idle_policy: persist` means persist up to the cap. Each empty cycle therefore costs at most about 1.5 TPU-h plus queue time. If the lock is held past the limit, the worker exits without re-queueing and without touching the holder's status.
- **Other projects' reservations** (8.3 TPU-h reserved on 2026-10-30) do not gate queueing or polling. If the account's TPU quota runs out mid-session, Kaggle ends the session. Per-shard uploads (§1.4.4) bound the loss to the shard in flight, and the next session resumes from the ledger.

#### 1.4.4 9-hour session limit: self-timed drain and re-queue

- **Uptime clock.** Started at the worker's first line, from `time.monotonic()`. The wall-clock start is recorded in `status.json`. Kaggle may count container start-up before the script runs, so the budget is 8.5 h, not 9.
- **Drain, at `session_budget_h − drain_margin_min` (default 8.0 h):**
  1. Stop starting new jobs or shards.
  2. Let the shard in flight finish if its measured time fits before 8.5 h. Otherwise checkpoint it at item granularity (the items scored so far are written; the rest return to pending).
  3. Upload outputs and the ledger: a new version of the results and status datasets.
  4. **Queue the successor:** `kaggle kernels push` of the *other* worker slug (a → b → a …). The two-slug scheme keeps a running session from pushing a new version of itself.
     - Re-queue happens when `requeue` is `always`, or when it is `if_work` and work remains.
     - It is skipped after a `stop` command, or if `max_tpu_h_per_week` would be exceeded.
  5. Write the final `status.json` (`state: drained`, next slug, reason) and exit 0, so Kaggle saves `/kaggle/working` as normal.
- **Hard backstop.** A watchdog thread forces steps 3–5 at 8.75 h even if a job is stuck. Ordinary progress never relies on the session's final output save, because every shard is uploaded as it finishes. A forced termination or quota cut therefore loses at most one shard, and nothing that is in the ledger.
- **Shard sizing.** Shards are sized from measured throughput so that one takes ≤ 20 minutes. The drain margin (30 min) therefore always covers one shard plus uploads. The router re-checks this after the first session's measurements.
- **Queue wait.** The successor is pushed about an hour before the current session ends. Kaggle runs one TPU session at a time per account, so it waits in the queue and starts after this one, and the lease rule stops it running jobs while the predecessor's heartbeat is fresh. A queue wait of 1–2 days is expected. The T4 fallback (1.4.5) covers long gaps for MayaZ work.

#### 1.4.5 T4 fallback (MayaZ jobs only)

- **Triggers:**
  - no TPU session has started within 72 h of a queue;
  - bring-up or parity fails twice;
  - measured TPU throughput is below the T4's.
- The router then dispatches the pending MayaZ shards to a 2×T4 kernel (4-bit variants) in GPU slots no generation needs. The backend-consistency rule (§1.2) applies, and each fallback dispatch is an approval stop.
- Side-project jobs are never moved to the GPU automatically.

#### 1.4.6 Merge, validation and tests

- **Merge.** Shards are unioned by item id with no duplicates or gaps, checked against the job's item file and sha. They are then validated (`mayaz-dataset-validate`) before any target file is built.
- **Local tests, light, with no TPU** (`tests/tpu_worker/`):
  - control parsing and schema;
  - version-gated polling with a fake API;
  - priority and exactly-once ledger semantics;
  - resume from a partial shard;
  - drain timing with a fake clock (budget, margin, backstop);
  - the two-slug successor choice;
  - the lease rule;
  - protected-id refusal;
  - sha mismatch refusal;
  - side-project isolation (no MayaZ paths in its env).
- **One Kaggle CPU dry run** of the whole loop with a stub model, with session_budget compressed to 15 minutes, before the first TPU queue.

#### 1.4.7 Approval in this design

- The first queue of the worker, and its re-queue policy, is part of execution approval.
- **MayaZ jobs:**
  - the pilot runs on whatever backend comes up first;
  - the full extraction is approved once, sized by the pilot, as a TPU-hour budget;
  - T4 fallback shards are approved one by one.
- **Side-project jobs** are the engineer's own commands in `control.json`. They are outside MayaZ's approval stops and never touch MayaZ data.

**Interaction with the loop.**
- The first generation trains on r9 targets and does not wait for teachers.
- Teacher targets become a backlog candidate (§4.3) as soon as the merged, validated targets for at least the families that passed the gate exist.

### 1.3 Phase 1 gate
- Data report, contamination scan and licence-provenance table, with the `releasable` flag per block.
- holdout-32 sealed.
- proxy-dev-32 reliability.
- Fable Phase 1 audit.
- **Compute:** teacher extraction runs on the TPU pipeline (§1.4), with T4 only as a fallback. Data builds run on Kaggle CPU. GPU quota is left for generations.
- The first generation does **not** wait for teachers. It trains on r9 targets (§4.2), and teacher targets enter later as a candidate change.

## 4. Phase 2: the agile generation loop (4 seeds each, judged on recipe means)

**Engineer decision 2026-10-30: no pre-written schedule.** This is the loop that ran the 17M phase. Each generation is designed from the previous one's data and its Fable audit. Nothing past the next generation is committed.

**Compute.**
- Estimate: the 32M runs at about 2.0–2.5× the 17M's per-item wall time. One 4-seed generation at 100k × 6 epochs is about 3–5 h on 2×T4, so every generation hits the "over 3 h" approval stop.
- Quota: 30 GPU-h per week, shared with teacher shards. Kaggle sessions stop at 12 h; one kernel is one generation.

### 4.1 The loop (one turn = one generation)

1. **Read the evidence.**
   - The generation's judged record (`research/v2-32m/judged_gN.json`).
   - The per-seed traces.
   - The Gate 1 slices with their baseline-only floors.
   - The per-family proxy readings and the target-arithmetic row (§7).
   - The length probe: each new incumbent is evaluated at 512 / 1,024 / 1,536 serving lengths on CPU, which sets `L_quality`.
2. **Fable post-generation audit** (`doc/audits/FABLE_AUDIT_G32_N.md`). It covers the verdict's reproduction, the logic, edge cases, memory traps and deviations from this roadmap. The engineer adopts or rejects each finding, and the decision is recorded.
3. **Failure analysis.**
   - Update `research/v2-32m/FAILURE_MODES.md`: each new failure gets an id, evidence, a root-cause hypothesis and a test.
   - Tier-specific: 17M causes are not assumed to hold at 32M (rules v2 §2).
4. **Design the next generation from the evidence.**
   - Exactly one change, unless a factorial with its aliasing is stated.
   - Chosen from the evidence; the backlog in §4.3 is a menu, not an order.
5. **Pre-register** in `research/v2-32m/generations/gN.amend.json`, committed before dispatch:
   - the spec;
   - predictions with numeric ranges;
   - a refuting pattern;
   - a next-step partition whose clauses are each resolvable above their family's noise (G19-3 and G21-2 fixed).
6. **Approval stop**, with the quota shown. Then dispatch, with the heartbeat.
7. **Judge** with the frozen tools (§5). Then go back to 1.

### 4.2 The first turn (the only fixed step, because there is no 32M data yet)

The first generation establishes the 32M baseline. Without a measured 32M, step 4 has no evidence to design from.
- **Recipe:** the 17M champion's recipe transplanted (r9, 6 epochs, its auxiliary terms).
- **lr:** a 2-seed screen over lr ∈ {5e-5, 8e-5, 1.2e-4} (labelled screen, never promotable), then the winner × 4 seeds.
- Its result becomes `research/v2-32m/best.json`.
- What it reads: the scale step 17M → 32M on calib-dev and the E/O families, and whether the 17M calib-dev ceiling (about .76) holds at 32M.

Every later turn is designed by §4.1.

### 4.3 Candidate backlog (unordered; each entry carries its evidence)

| Candidate | Evidence that motivates it | Cheapest test |
|---|---|---|
| 100k mix (§1.1) vs r9 | The E/O gap to Laya (§7); data scaling unmeasured at 32M | 2 recipes × 4 seeds |
| LLM-teacher soft targets (§1.2) | 17M: KD from 68M gave +2 pt; the families that pass the teacher gate | targets on / off |
| Segment embeddings + an auxiliary injection head | F11 injection collapses (8 of 48 17M seeds since g10) | 1 recipe |
| EMA of weights | seed variance (calib-dev seed SD .015) | 2×2 with the above |
| Target sharpening / confidence-regularised KD | easy items need confident targets | 1 recipe |
| Epochs 4 vs 6 | g18: 4 epochs under-trained at 17M (C6); unmeasured at 32M | 1 recipe |
| Length curriculum (last epoch at 1,024 positions) | 53 of 111 hard items truncated; affordable after Phase 0 | only if the length probe slope is ≥ 0. **D4:** its extra GPU budget is approved only if a 4-seed recipe **demonstrably** improves quality: ≥ 2 SE on the selection score **and** a gain on the long-state families, with no Gate 1 regression, on free Kaggle resources. Otherwise the 512-position recipe stays. |
| Shared-state attention mask | untested at 17M; enables cached-state serving | 1 recipe |
| 128-option schema extension / per-K temperature | K = 128 is the weakest wide_k cell | 1 recipe |
| Listwise loss re-test | failed at 17M (g21); untested at 32M capacity | 1 recipe |
| Data-cap step above 100k | only on a measured data-scaling slope; an engineer decision | 1 recipe |
| Bilevel autoresearch mechanisms | when 2 turns in a row stay inside the noise | `mayaz-bilevel-autoresearch` |

New candidates enter the backlog from failure analysis (step 3) at any time.

## 5. Evaluation stack per generation (unchanged tools, frozen hashes)

- **Gate 1:** the nine suites (`ratchet.py`), with baseline-only floors reported beside the pooled floors.
- **Gate 2:** JevBench public-231, setting C, as the no-regression anchor (repaired rule: the recipe mean no more than 3.0 pt below the best-ever mean, and the item-CI lower bound above −6.5 pt). **Never used to select.**
- **Selection:** calib-dev; proxy-dev-32 half A (D1); yes/no dev.
- **Reported, not selected on:** the diagnose halves (PAWS, CondaQA, prompt-injections, fast-decisions), the pressure set (aggregates only, credited to gazelle93), ContractNLI.
- **RSS:** the replay path with the Phase 0 artefact, plus the JevBench path.
- **Ledger:** `mayaz-experiment-tracker`, one row per run (config, commit, data sha, metrics, verdict).

## 6. Phase 3: freeze and the single target reading

1. **Crowning rule (D2, engineer 2026-10-30):** the crown goes to the model that has reached the ceiling and has the **highest overall accuracy**.
   - **"Reached the ceiling":** the phase stopped by the §8 rule, or by victory.
   - **Candidate pool:** every 4-seed recipe that was ever an incumbent, with each of its seeds and its greedy soup.
   - **"Overall accuracy":** pooled top-1 accuracy over the selection sets, calib-dev plus proxy-dev-32 (both halves), computed per candidate. Ties are broken by lower injection error (the 17M precedent).
   - **Confirmed by the engineer (2026-10-30):** overall accuracy means accuracy on the internal selection sets (calib-dev + proxy-dev-32), never JevBench. That keeps the single target reading in step 6 clean.
   - Candidates must pass every Gate 1 floor and the Phase 0 memory gate on the replay path.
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
1. Every backlog candidate (§4.3, including those added during the loop) has either been run as a 4-seed recipe, or been retired by a recorded engineer decision citing the evidence, typically a Fable finding. At least one engineer-approved data-cap step above 100k is among those run.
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
| 1.2 | Kaggle 2×T4 kernels with vLLM (the Phase 1b `kaggle/dualteacher` stack), a new resumable `teacher32` scorer |
| Every generation | `kaggle_stage_v2gen.py` / `run_v2gen.py` (with heartbeat), `mayaz-job-monitor`, `mayaz-eval-gate`, `mayaz-experiment-tracker`, the Fable audit gate |
| Loop step 4 when progress stalls | `mayaz-autoresearch`, `mayaz-bilevel-autoresearch` |
| 6.2 | `mayaz-calibration-fit` |

## 10. Engineer resolutions (2026-10-30)

| ID | Resolution | Where |
|---|---|---|
| D1 | Approved: proxy-dev-32, built from non-training sources | §1.1 |
| D2 | The crown goes to whichever model reaches the ceiling with the highest accuracy on the internal selection sets (calib-dev + proxy-dev-32); confirmed | §6.1 |
| D3 | No latency cap; time is never throttled | §0.6 |
| D4 | The budget for 1,024-token training is approved only if it demonstrably improves quality on free resources | §4.3 |
| D5 | Teacher line-up approved: Qwen, Mistral, Phi; chat-bias-free extraction with permutation averaging | §1.2 |
| D6 | GPU split approved; teacher extraction offloaded to the asynchronous TPU pipeline, with T4 as fallback | §1.4 |

**TPU access.** The engineer's Kaggle API token is already set up in the environment (2026-10-30), so no new Secret is needed. The 8.3 TPU-h reserved for other projects do not block this pipeline (§1.4.3).

## 11. Execution order after approval (nothing before it)

1. **Build and test the TPU worker** (§1.4.6): local unit tests, then the Kaggle CPU dry run. Then **queue `mayaz-tpu-worker-a`** with `control.json` v1 (cache the three teachers, then the pilot jobs on training-pool fold items). It persists, self-drains before 9 h and re-queues per §1.4.4.
2. **Kaggle CPU, in parallel:** build holdout-32 (sealed) and proxy-dev-32 (reliability gate), then the 100k data mix and its scans.
3. **Phase 0 (CPU only),** in parallel with step 2: chunked attention, INT8 + embed8, allocator A/B, memory model, dynamic token cap and soak. Fable Phase 0 audit at its end.
4. **First generation (§4.2)** on GPU once holdout-32 and proxy-dev-32 exist. It does not wait for Phase 0 or the TPU.
5. **Whenever the TPU provisions:** pilot, teacher gate, then the full extraction (one TPU-hour approval). Merged targets join the backlog.
6. **The agile loop (§4.1),** one approved generation at a time.

## Appendix A: audit of the research plan

### A.1 Code-level findings (verified against this repo)

| # | Plan claim | Finding | Effect on this roadmap |
|---|---|---|---|
| C1 | R1: "at batch 1 there is no padding, so global layers need no mask at all" | **Wrong for MayaZ.** Global layers carry a segment mask: options are invisible to each other and shared tokens see everything (`encoder.py:attention_masks`). | 0.1 keeps query chunking but builds each chunk's mask rows on the fly. Memory saving is preserved; no `[L, L]` tensor. |
| C2 | R2: banded attention via sequence-offset blocks of 64 and a 192-wide K/V slab | **Wrong for MayaZ.** The local window is in **position ids**, which are shared across options (the parallel layout), so it is not a band in sequence offset. A shared token near the end of the prefix sees the start of every option. | 0.1 chunks local layers too (exact). 0.2 is a structure-aware gather, kept only if it measures faster. |
| C3 | R4: INT8 embeddings need `GatherBlockQuantized` or a manual Gather + Mul | Already implemented: `quantize_embed8` uses standard ops with per-row scales. V1-32M embed8 read **98.9%** against fp32 on 1,000 items (INT8 alone 99.1%), missing the 99% gate by 1 item. | 0.3 re-gates on the chunked graph, with a fallback ladder. |
| C4 | Option-tournament chunking as new serving logic | Already in the server: `mayaz.model.tournament` runs for K above the direct maximum (`schemas.py` allows up to 256 options). | 0.6 re-uses it; it adds the canonical order and a test. |
| C5 | The predicted-RSS table assumes the HF ModernBERT export | MayaZ exports its own encoder (SDPA with boolean masks). The plan's coefficients are anchored on our bench, so they remain usable as predictions. | 0.5 measures the real coefficients. |
| C6 | "Epochs: 4 instead of 6 … your fatigue result says extra epochs did not help" | **Misread.** g18 falsified fatigue **and** found 4 epochs under-trained: PAWS .254 → .324, calib-dev .748. | 6 epochs stays the default; "4 vs 6 epochs" is a backlog candidate (§4.3). |
| C7 | G1 kill gate: "fail → move to 68M"; a fixed G1–G5 week plan; Laya as a teacher | Removed by the mandate (no pivot), by the agile-loop decision and by the teacher decision (2026-10-30). | The first generation sets the baseline only (§4.2); teachers are open LLMs (§1.2). |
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
| CC BY 4.0 | Banking77, MASSIVE, HWU64 (eval only: reserved, §1.1 amendment), MuSiQue, HelpSteer2 |
| CC BY 3.0 | CLINC150 |
| CC0 | SNIPS (eval only: reserved) |
| BSD-3 | DocNLI (out of the mix: SQuAD-origin rows reserved) |
| Apache-2.0 | ToolBench (repo licence; built from RapidAPI data), BFCL |
| MIT | API-Bank, UltraFeedback (both eval only: reserved) |
| ShareAlike | BoolQ (CC BY-SA 3.0), MTOP (CC BY-SA 4.0) |
| Mixed | MNLI (cc-by-3.0 / cc-by-sa-3.0 / mit / other) |
| Non-commercial | ANLI (CC BY-NC 4.0) → `releasable: false` |
| Unstated | TREC → `releasable: false` |

**ATIS is dropped, for a non-licence reason.** It is distributed only through the paid LDC catalogue (LDC93S5), so it cannot be obtained under the **$0 budget** rule. SNIPS, MTOP and HWU64 cover the same slot-intent family.

## Execution log (after approval 2026-10-30)

- **TPU worker built and tested.** `kaggle/tpu_worker/worker.py`, `scripts/tpu_router.py`; 10 local tests (cbd820b).
- **Kaggle CPU dry run** (`mayaz-tpu-dryrun-a` → `-b`, 15-minute budget, ledger `doc/runs/tpu_worker_dryrun_ledger.json`). **PASS:**
  - authenticated with the engineer's existing token;
  - control v2, published while worker A was running, was picked up within one poll, and the injected job ran first by priority;
  - A idled while polling instead of exiting, then drained at 0.17 h and queued B on the other slug;
  - B took the free lease, idled, drained at 0.17 h, and did not re-queue (chain cap);
  - 3 jobs ran exactly once (12 + 3 + 2 shards), with 0 failures; quota-week hours were tracked.
- **Production TPU worker queued:** `mayaz-tpu-worker-a`, TPU (v5e-8 per the engineer's logs; the probe confirms). Control v1 holds one command, `mz-probe-1` (devices, HBM, disk, libraries). The teacher extractor and pilot jobs follow by command.
- **Phase 0.1 chunked attention** (1b0d29c): exact against the dense path; no `[L, L]` tensor in the graph (dense negative control).
- **Phase 0.6 token-cap logic** (cbbae47).
- **Phase 0 memory bench staged, not dispatched** (76457ea).
- **Hard 90-minute idle limit** added (engineer fix, 2026-10-30); 13 worker tests. Control v2 carries the fixed worker code, and worker A was re-pushed with it.
- **Phase 0.1 and 0.6 approved as built** (engineer, 2026-10-30). Memory bench `mayaz-v2mem32` dispatched on the rebuilt code dataset.
- **Phase 0 memory bench result** (`doc/runs/v2mem32_bench.json`; Kaggle CPU, untrained head, limits not enforced). Peak VmHWM at the 1,536-token cap, with latency on one full core:

  | Variant | Peak | Latency |
  |---|---|---|
  | dense fp32 | 495.7 MB | 4.82 s |
  | **chunked fp32, q_c 128** | **319.5 MB** | 2.35 s |
  | chunked fp32, q_c 64 | 340.9 MB (358 at 1,435 tokens) | 2.09 s |
  | chunked fp32, q_c 256 | 515.8 MB | 2.70 s |
  | chunked 128 + INT8 | 305.4 MB (353 at 1,435 tokens) | 2.45 s |
  | **chunked 128 + INT8 + embed8** | **243.9 MB** | 2.12 s (load 132 MB, file 36.8 MB) |

  - Chunked vs dense parity: max |Δlogit| 2.5e-6, argmax 5/5 at every q_c.
  - **q_c = 128 is adopted.** Both 128 artefacts clear 400 MB on this path; the replay path is still to measure (0.4).
  - The quadratic memory fit is a poor model: arena step growth gives non-physical negative linear terms and residuals up to 42 MB. **memcap therefore inverts a conservative step envelope over the measured peaks** (running maximum + 10% margin, steepest-slope extrapolation; `MemEnvelope`) instead of `base + aL + bL²`.
  - The INT8 / embed8 agreement gate (0.3) needs a trained checkpoint, so it runs on the first generation's model.
- **TPU preflight (engineer requirement, 2026-10-30).** Before anything else runs, the worker counts TPU chips: `jax.devices('tpu')` first, then `/dev/accel*` device files. With 0 chips it aborts at once (Kaggle can silently start a TPU request on a 4-CPU machine). It does not idle, does not re-queue, and publishes one `aborted_no_tpu` status. With fewer than 8 chips it logs a warning.
- **Platform constraint found on 2026-10-30: one batch TPU session per account, running and queued together** ("Maximum batch TPU session count of 1 reached").
  - A draining session therefore cannot queue its own successor, so §1.4.4 step 4 is replaced: at the drain, the worker pushes a CPU re-queuer notebook (`kaggle/tpu_worker/requeuer.py`, slug `mayaz-tpu-requeuer`). The re-queuer carries the successor's code and `TpuV5E8` metadata, retries the TPU push every 30 s until the slot frees, and gives up after 45 minutes, leaving the re-queue to the router.
  - Kernel pushes now raise on refusal. Earlier, two re-pushes of worker A were silently refused, so Kaggle still holds its stale version 1 (old code, `Tpu1VmV38`) in the queue. Control v4+ sets `idle_policy: timeout` (90 min), which that old code also obeys. Cancelling the stale run needs the engineer: the API cancel is denied to this session.
  - 18 worker tests.
- **Generation 1, g32-1 (lr screen; 3 lr × 2 seeds, 2.36 h; d60b891).** calib-dev recipe means: lr 5e-5 .7928, 8e-5 .7890, 1.2e-4 .8061 (17M g20 recipe .7607). Pre-registered rule: the .0133 gap exceeds one seed SE (.011), no arm excluded, so lr 1.2e-4 is chosen; partition (a), confirm with seeds 2–3.
  - Predictions: calib-dev missed upward (.8061 vs the predicted .765–.785); best lr missed (1.2e-4, not 8e-5); the rest held.
  - Flag: the chosen lr is the top of the grid.
- **g32-1c (confirm, lr 1.2e-4 seeds 2–3; b620050).** calib-dev .7966 / .7932, so the 4-seed baseline is **.8005** (seed SD .0071), +4.0 pt over the 17M recipe. The first two seeds read high (.8061 vs .7949): a 2-seed winner's curse. Injection error by seed .047 / .022 / .218 / .297 (none over .40). `research/v2-32m/best.json` = g32-1-lr12e5 (4 seeds), the 32M baseline.
- **Fable audit G32-1: PASS WITH FIXES** (`doc/audits/FABLE_AUDIT_G32_1.md`, e6bc430). Every judged number reproduces from the raw run files. **The engineer adopted all ten findings G1–G10 (2026-10-30)** and declined the TPU training speed test (Kaggle's TPU queue wait outweighs it).
  - G1: proxy-dev-32 scoring sweep dispatched on Kaggle CPU (`mayaz-proxy32-sweep-s0/-s1`, 59 models; dataset `mayaz-proxy-dev-32`).
  - G2: reserved-sources amendment (§1.1) and `RESERVED_SOURCES` enforcement.
- **Length probe, baseline g32-1-lr12e5 × 4 seeds** (Kaggle CPU `mayaz-v2-cpu-lenprobe`, 45 min; `doc/runs/length_probe_g32-1.json`). Serving length = render `max_positions` (the state's position span; `max_tokens` stays 1,536). Seed means:

  | Set | items cut at 512 | 512 | 1,024 | 1,536 | long-item gain at 1,536 (SE) |
  |---|---|---|---|---|---|
  | Gate 1 needle | 240 | .508 | .593 | **.626** | **+.118 (.014)**, every seed +.09 to +.16 |
  | calib-dev | 16 | .8006 | .8006 | .8006 | 0 |
  | proxy-dev-32 A | 100 | .584 | .586 | .586 | +.010 (.026) |
  | proxy-dev-32 B | 115 | .543 | .546 | .545 | +.009 (.008) |

  - Needle by depth (seed s0): the last third goes from .35 at 512 to .59 at 1,536. The needle error is mostly the answer being cut off, not a reading failure.
  - No set regresses at any length; 1,536 is validated as `L_quality`. Serving at 1,536 positions changes the release's render and waits for the engineer.
  - proxy-dev-32 here is the version before the routing id fix; routing states are short, so the long-item rows are unaffected.
- **G6 replay at 1,536 tokens, seeds s0 and s2** (Kaggle CPU `mayaz-v2-cpu-replay`, 21 min; `doc/runs/replay_g32-1.json`; setting C, one uncapped core). **As deployed (`MALLOC_ARENA_MAX=2`) the 400 MB budget fails**: peak VmHWM 439.6 / 434.8 MB, 5 of 8 request orders over budget, a 55 MB spread by order (glibc heap growth after mid-size shapes such as 2,000 chars × K 20). With `MALLOC_MMAP_THRESHOLD_=65536` + `MALLOC_TRIM_THRESHOLD_=0` the peak is flat at 299.3 / 299.4 MB in every order (the load-time high-water mark; RSS back to 246 MB after each request), at about twice the latency (K = 2 p50 0.47 s → 0.90 s; 21+ p50 1.5 s → 3.1 s). The allocator choice is the open Phase 0.4 decision.

- **2026-10-31, Phase 0.4 P1 test (pre-registered before results).** The engineer rejected mmap64k (2x latency breaks the Render deployment philosophy). P1 (ONNX Runtime arena, kSameAsRequested, shrink every run, initializers outside the arena; `MAYAZ_ORT_ALLOCATOR=p1`) is replayed against the deployed policy at render max_positions 1,536 on g32-1 s0 and s2 (cpujob `replay_p1`). **Pass:** every order's peak VmHWM <= 400 MB on both seeds, and p50 and p95 latency within +5% of deployed in every option-count bucket. On a fail, nothing is traded for memory: a Fable agent designs a new serving architecture with zero loss in quality, accuracy or latency. The proxy-dev-32 re-score (routing id fix) was dispatched the same day.
- **2026-10-31, Phase 0.4 P1 result: PASS** (Kaggle CPU `mayaz-v2-cpu-replay-p1`, 19 min; `doc/runs/replay_p1_g32-1.json`; setting C, served at max_positions 1,536, 4 orders x 2 passes, g32-1 s0 and s2). Deployed policy: peak VmHWM 455.4 / 430.8 MB, 5 of 8 orders over 400 MB, spread up to 82 MB by order. **P1: 307.1-314.6 MB, 0 of 8 orders over, spread <= 7.5 MB; p50 2.7-6.0% faster and p95 15.6-19.7% faster than deployed in every bucket.** P1 is the 32M serving policy, pending the engineer's deploy decision; the Fable redesign is not triggered. Not yet covered: the 0.4 drift criterion over 2,000 requests (this replay is 256 per order), and output parity was checked on the tiny-model test only, not on the 32M releases.
- **2026-10-31, G1 re-score after the routing id fix** (Kaggle CPU sweep s0 / s1, 45 / 31 min; `doc/runs/gate_0.4_32m.json`). The gate now sees 1,500 items (routing n 150). Selection-score split-half **.898** (recipe bootstrap CI .791-.941; leave-one-recipe-out .877-.903; fixed halves A/B .896; seed split .905): PROVISIONAL PASS at 0.8. Routing family split-half .646 (was unmeasurable); fact stays unreliable (.077, not a selection family). JevBench agreement Spearman -.08 (CI -.48 to .36), reported only.
- **2026-10-31, P1 safety checks and length ceiling (pre-registered before results).** The engineer approved both. If the checks pass, P1 plus max_positions 1,536 becomes the 400 MB server default. cpujob `p1check` (Kaggle CPU, g32-1 s0 and s2). **Pass:**
  - **Drift:** 2,000 seeded random requests at max_positions 1,536, with no server crash. VmRSS slope after request 200 must be < 0.1 MB per 1,000 requests, and peak VmHWM must stay <= 400 MB.
  - **Parity** (`scripts/allocator_parity.py` on calib-dev, needle and proxy-dev-32 A): argmax agreement must be 100% in every set and max |Δlogit| <= 1e-4.
  - Note: one local pytest run of the parity test crashed the interpreter once and could not be reproduced in 5 reruns.
- **Length ceiling probe** (cpujob `lenprobe_gpu`, Kaggle T4 x2, onnxruntime-gpu, 4 baseline seeds): max_positions 512 / 1,024 / 1,536 / 2,048 / 3,072 / 4,096. For lengths above 1,536, max_tokens = L + 1,024 (`render_for`). The engineer asked for 2,048 and 3,072; 4,096 was added so every Gate 1 needle state (longest 3,887 tokens) is seen whole.
  - Only the needle suite has enough long items to read: 87 states run past 2,048 and 78 past 3,072. The proxy-dev-32 halves have 10 each past 1,536.
  - The 512 / 1,536 rows cross-check the CPU probe.
  - Measures only; any serving length above 1,536 needs its own memory gate.
- **2026-10-31, Fable G32-1 G1 closed (adopted).**
  - **Records:** `research/v2-32m/best.json` seeds[].proxy now points at the proxy-dev-32 re-score, with A/B per seed:
    - s0 .607 / .619; s1 .579 / .593; s2 .596 / .634; s3 .601 / .614;
    - recipe mean A .5956, B .6150.
    - The 17M-set score is kept as proxy_17m_set and is never used to select.
    - judged_g32-1 / g32-1c carry proxy_dev_32 per run; their proxy_A becomes proxy_A_17m_set.
  - **Code:** `mayaz.tiers.proxy_set` / `check_proxy_scores`. The judge reads the tier's proxy items and refuses scores from the other tier's set (checked by item id). The v2gen kernel scores 32M runs on proxy-dev-32 from its private dataset (`proxy_job`).
- **2026-10-31, P1 drift: PASS** (`doc/runs/drift_p1_g32-1.json`, Kaggle CPU 25.5 min). 2,000 requests per seed at max_positions 1,536, with no crash:
  - **Peak VmHWM:** 304.2 / 309.5 MB.
  - **VmRSS slope after request 200:** −0.36 / −0.30 MB per 1,000 requests.
  - **VmHWM growth:** 1.8 / 2.2 MB between requests 50 and 200, then 0.1 MB.
  - **Parity:** not run. `allocator_parity.py` was missing from the code package's script list, as `length_probe.py` had been before the first probe. It has been added and parity re-dispatched alone (cpujob `p1parity`).
- **2026-10-31, length ceiling probe** (`doc/runs/length_ceiling_g32-1.json`, Kaggle T4 x2, 4 min, 4 seeds, CUDA confirmed).
  - **Needle accuracy:** .508 / .593 / .626 / .623 / .666 / .673 at 512 / 1,024 / 1,536 / 2,048 / 3,072 / 4,096.
    - Gain over 512: +.157 at 3,072 and +.165 at 4,096 (SE .010).
    - All seeds rise from 2,048 to 3,072. 2,048 is flat against 1,536.
  - **Needle by depth:**
    - Last third: about .37 at 512, about .74 at 4,096.
    - First third: drifts down slightly, from about .65 to about .61.
  - **Other sets:** calib-dev is identical at every length; proxy-dev-32 changes by ≤ .006.
  - **No break up to 4,096**, the length at which every needle state (longest 3,887 tokens) is whole. A break above that cannot be read from this suite.
  - **CPU cross-check:** calib-dev and needle match the CPU probe exactly. The proxy rows differ because the CPU probe ran on the pre-fix files.
- **2026-10-31, P1 parity: PASS; server default locked** (`doc/runs/parity_p1_g32-1.json`, Kaggle CPU 23 min). On g32-1 s0 and s2 (calib-dev 1,315, needle 240, proxy-dev-32 A 738), P1 and arena off give bit-identical logits on every item: argmax 100%, max |Δlogit| 0.0.
  - With drift (above) also passing, the engineer's 2026-10-31 rule applies.
  - **New default:** ONNX Runtime arena policy P1, set by `server/app/main.py` and the Dockerfile (`MAYAZ_ORT_ALLOCATOR=p1`).
  - **Serving length:** V2 releases, which ship render.json, serve at max_positions 1,536 (`SERVE_MAX_POSITIONS`, override `MAYAZ_MAX_POSITIONS`). The tournament path (K > 64) keeps 512.
  - **V1 artifacts** (no render.json, never probed at 1,536) stay at 512. The configured mayaz-32m tier in `server/app/models.json` is still the V1-family asset, so 1,536 takes effect with the first V2 32M release.
  - `replay_server.py` keeps the pre-P1 server as variant `arena_off`.
- **2026-10-31, Phases 0.5 / 0.6: the dynamic RAM-aware token cap is wired into the server and verified** (engineer decision 2026-10-31).
  - **Memory curve** (`doc/runs/memcurve_g32-1.json`, `research/v2-32m/memcurve_32m_chunked_fp32.json`; Kaggle CPU, P1, s0 / s2 within 9 MB):
    - Peak is flat at 279–288 MB up to 1,573 tokens.
    - Past that it grows quadratically, because the chunked graph fixes chunk starts only up to l_max 1,536: 393 MB at 2,085 tokens, 807 at 3,109, 1,423 at 4,133, 2,252 at 5,157 and 5,622 at 7,973.
    - The fitted quadratic of 0.5 is not used. The server inverts the conservative step envelope (+10%) and never goes past the longest measured length.
  - **Start-up:** `Model.configure_cap`, called from `main.py` lifespan, does the following in order:
    - detects the limit (cgroup v2 / v1, MAYAZ_MEM_LIMIT_MB, the Render default, MemTotal);
    - measures overhead as RSS after a warm-up minus the curve's `rss_ref_mb`;
    - sets the budget to 400/512 of the limit minus that overhead (the server's 400 MB rule, not 0.8);
    - serves the length probe's render family: positions ≤ 4,096 for V2 and 512 for V1; max_tokens 1,536, or positions + 1,024 above 1,536.
  - **Fallback:** the cap stays static without a curve matching the graph (file size, allocator) or with MAYAZ_MEMCAP=off.
  - **Requests and audit:**
    - 413 with the cap and no request text when the options alone do not fit;
    - `X-MayaZ-Token-Cap` / `Max-Positions` / `Cap-Mode` headers and `/model` memcap;
    - a watchdog that shrinks the cap by 10% when a request lifts the peak past the budget, and never loosens it.
  - **End-to-end check** (`doc/runs/memcap_verify_g32-1.json`): the real server, with states up to the API's 20,000 characters. Peak stays inside the budget at every limit, and the watchdog never fired.

    | Limit | Cap (positions / tokens) | Basis | Peak | Budget | Overhead |
    |---|---|---|---|---|---|
    | 512 MB | 1,536 / 1,536 | memory | 311.8 MB | 400 | 33 MB |
    | 1 GB | 1,792 / 2,816 | memory | 686.1 | 800 | 36 MB |
    | 2 GB | 3,072 / 4,096 | memory | 1,426.3 | 1,600 | 30 MB |
    | 4 GB | 4,096 / 5,120 | quality | 2,248.2 | 3,200 | 35 MB |

  - **Not yet live on Render:** the configured mayaz-32m tier is the V1-family asset. Its graph size differs from the curve, so the server runs static. The cap goes live when a V2 32M release ships with memcurve.json beside the model.
- **2026-10-31, Generation 1 closed: Fable G32-1 G3, G4, G5 and G10 done; all ten findings now closed.**
  - **G3, records:**
    - `scripts/v2_judge_generation.py --baseline` writes a tier's first-baseline record from the raw kernel files. It takes several kernels, can be restricted to named recipes with `--recipes`, and reads tier-set proxy scores from `--proxy-dir`.
    - `judged_g32-1.json` / `judged_g32-1c.json` are now judge-written, and reproduce every hand number: calib-dev .7928 / .7890 / .8061 and the 4-seed .8005 (SD .0071, SE .0035), JevBench, proxy-dev-32 A / B, yes/no balanced accuracy, every Gate 1 slice, the §7 row (110.75 of 231, gap 24.25) and the F12 PAWS shares. The only difference is noise .1088 vs the hand .1087, the hand's rounding (G8a).
    - The narrative "decision" blocks carry over, labelled. `times` shows the amendment committed before the first GPU use and before the first result.
  - **G3, rule:** the judge now applies the §1 promotion rule for 32M (`promotion_2se`): recipe-mean selection score ≥ baseline + 2 × SE, SE = pooled seed SD / √4. The 17M judging stays as locked.
  - **G4:**
    - `best.json` carries the unbiased confirm-pair reading .7949 beside the biased .8005.
    - It also carries `rss_replay_peak_mb`: arena off at 512 positions 439.6 / 434.8; P1 at 1,536 positions 314.6 / 310.1; P1 drift 304.2 / 309.5.
    - The Gen 2 amendment states 4 seeds per decided arm and the threshold in points.
  - **G5:**
    - "No seed over .40" is the existing `seed_max_error` criterion.
    - The new `mean_max_delta` criterion holds the recipe-mean injection error to the baseline + an absolute margin (the audit proposes .146 + .02, not the .149 MAD floor). The Gen 2 amendment sets the numbers.
    - Each seed's minimum wording recall is now reported in judged records (baseline: .94 / .95 / .67 / .36).
  - **G10:**
    - Downloaded `generation.json` and `train_summary.json` (lr5e5-s1, lr8e5-s0, lr8e5-s1), plus the full s2 and s3 releases and s3's checkpoint. All four baseline seeds now load, at the same graph size and tokenizer.
    - The unchosen lr8e5 arms carry `PARTIAL.json`, since their weights are not used.
    - `tests/data/test_dev_locks_32m.py` checks proxy-dev-32 A / B and holdout-32 against their manifests.
