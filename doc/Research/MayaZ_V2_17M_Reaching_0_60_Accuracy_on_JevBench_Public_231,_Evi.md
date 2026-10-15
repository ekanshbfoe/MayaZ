# MayaZ V2 (17M) → ≥0.60 raw accuracy on JevBench public-231: what the evidence supports and a 5-week plan

**Bottom line:** At 17M, 0.60 raw accuracy (139/231) is possible but unlikely. My central forecast for a well-run 5-week program is 0.55–0.57 as a multi-seed mean, and I put the chance that the mean clears 0.60 at about 20–25%. One important correction to the dossier: most of the Laya gap (29 of 36 items) is on the **easy and standard tiers, not the long hard items**, so long context is the third lever, not the first.

**TL;DR**
- **Where the gap is:** Laya scores 0.958 / 0.694 / 0.351 (easy / standard / hard), [github](https://github.com/strands-labs/strands-decider/blob/main/evaluation/jevbench.md) which is 46 + 50 + 39 = 135/231. M1 scores 35 + 32 + 32 = 99. Laya reads only ~320 state tokens and still beats M1 by 11 items on easy and 18 on standard, against just 7 on hard. Every published small encoder sits between 0.34 and 0.39 on the hard tier. So the cheap points are the M1 failures on easy items, the noul yes/no bias, and standard-tier judgement quality.
- **Teacher and context:** The current 68M teacher (0.498 public accuracy) is weaker than the 0.60 target. The biggest single recipe change is to switch to a $0 teacher that is stronger than the target: Kev-4B (self-reported 0.758 public-231), or Kev-0.8B as a fallback. For context, use query-conditioned "select-then-read" at 1,024 positions; it fits the 400 MB budget easily. Naive 4,096-token export does not fit, because a dense 4×4096×4096 fp32 attention-score tensor is 268 MB per layer.
- **Selection and odds:** Build a JevBench-free proxy dev set, judge recipes on ≥4-seed means, deploy a greedy weight soup, and read JevBench once per final candidate. At n=231, one reading carries about ±6 points of 95% sampling error, so a single "0.60" cannot be told apart from 0.56. If 0.60 must be reliable, the evidence points to 68M with this recipe (V1 68M was already +7.4 points over 17M), or to a cascade.

## Key Findings

1. **The public set is 48 easy + 72 standard ("original") + 111 hard = 231, split by type into 139 choice, 74 noul and 18 score.** [github](https://github.com/munod/tachyone/issues/3) There is no judge tier among the public items; the judge tier is held out. [huggingface](https://huggingface.co/AlexWortega/openjev) The 72 standard items look like 6 families × 12 (routing, intent, policy, adequacy, ordinal, extraction), which is what verdict-small's per-family scores in twelfths imply. [github](https://github.com/munod/tachyone/issues/3) [arxiv](https://arxiv.org/html/2610.02076v1) The 111 hard items split into adversarial 6, ambiguous 7, judge_hard 17, long_policy 19, multi_hop 18, probability 10, routing_hard 5, temporal_numeric 15, tradeoff 6 and trap 8 (from the TDE general v0.1 bench request). [github](https://github.com/fstandhartinger/jevbench/issues/73) [github](https://github.com/fstandhartinger/jevbench/issues/88)
2. **Laya's 0.584 does not come from long context.** The maintainer ran Laya through its own package at a 512-token budget per question, and "long hard-tier states are cut by the package itself". [github](https://github.com/fstandhartinger/jevbench/blob/main/RESULTS-v1.2.md) Laya's card puts the state at ~320 tokens. [huggingface](https://huggingface.co/convaiinnovations/laya) Laya-typed-decisions has a 1,024 context but scored *lower* on JevBench public (53.7% vs 58.9% in LangWatch's run). [langwatch](https://langwatch.ai/compare/jev-benchmark) [flowtivity](https://flowtivity.ai/blog/laya-open-source-jev-alternative/)
3. **The hard tier is capability-bound for every encoder.** Measured or reported hard accuracy: Laya 421M 0.351, jeff 400M 0.387, openJev Verdict 151M 0.382, TDE 150M 0.342, TDE-large 395M 0.369 (41/111). [github +4](https://github.com/fstandhartinger/jevbench/issues/73) Even a 1.9B Qwen model (strands-decider v19) reaches only 0.505. Its long_policy score stayed at 0.368 with the whole document in context, against a 0.301 chance rate, and a 1,024→3,072 window sweep gained just +1 item of 231. [github](https://github.com/strands-labs/strands-decider/blob/main/evaluation/jevbench.md) [github](https://github.com/strands-labs/strands-decider/blob/main/evaluation/jevbench.md)
4. **Encoder results by size.** On public-231, encoders land roughly here: ~0.55 at 150M (Phocinae v1.1 0.5455 self-reported; Verdict ~0.554; TDE ~0.563 implied), 0.584 for Laya at 421M, and 0.628 for jeff and TDE-large at ~400M. [langwatch +3](https://langwatch.ai/compare/jev-benchmark) A 17M model at 0.60 would beat every published 150M encoder.
5. **Distillation keeps most of a teacher's quality at 17M, but it cannot exceed the teacher.** Ettin-reranker-17m, distilled with pointwise MSE from a 1.54B teacher, scores 0.5576 NDCG@10 against the teacher's 0.6115, about 91% of teacher quality; 68M reaches 0.5915. [huggingface](https://huggingface.co/blog/ettin-reranker) [huggingface](https://huggingface.co/cross-encoder/ettin-reranker-17m-v1) The current 68M teacher (0.498) therefore caps what KD can add. Kev-4B (0.758 public-231, Apache-2.0, 8,192 validated context) is the right teacher. Kev-0.8B (60.2% public in LangWatch's run) is a T4-safe fallback. [langwatch](https://langwatch.ai/compare/jev-benchmark) [huggingface](https://huggingface.co/jaredpalmer/kev-4b)
6. **The lr 2e-4 instability may come from batch size, not lr.** The Ettin reranker recipe trains the 17M backbone at lr 2.4e-4 with a global batch of 1,024. [huggingface](https://huggingface.co/blog/ettin-reranker)

## Details

### 1. JevBench anatomy and gap decomposition

**What is verified:**
- **Tier weights (v1.2/v1.3 Intelligence):** hard 30%, easy 14%, standard 28%, judge 28%. v1.3 makes it chance-corrected per tier. [github](https://github.com/fstandhartinger/jevbench/blob/main/RESULTS-v1.2.md) [github](https://github.com/fstandhartinger/jevbench)
- **Hard tier content:** "long multi-condition policy documents (2-6k tokens), priority trade-offs, deliberately ambiguous cases…, traps, multi-hop lookups, date/number reasoning, adversarial distractors, subtle answer-judging, overlapping routing, and probability items with an exact gold distribution". It was written by Claude Opus 5 and GPT-5.6 Sol and frozen before any system ran. [github](https://github.com/fstandhartinger/jevbench/blob/main/RESULTS-v1.2.md) [github](https://github.com/fstandhartinger/jevbench)
- **v1.4:** added 308 sealed decisions and reduces Intelligence when the public-to-sealed gap exceeds 25 points. [tomrochette](https://webmaster.tomrochette.com/agents/hybrid-execution/jevbench/) [github](https://github.com/fstandhartinger/jevbench/releases/tag/v1.4.0)
- **v1.5:** weights Choice/Noul/Score equally, with tiers easy 0.1 / standard 0.2 / judge 0.3 / hard 0.4. [github](https://github.com/fstandhartinger/jevbench/blob/bb05a335bc809e61b20c0f745d25499a82b326fc/docs/METHOD-v1.5-ADDENDUM-HEADLINE-A-EQUAL-TYPES.md) [benchmarkheaven](https://benchmarkheaven.com/jev-models)
- **v1.6.1:** each system answers 1,500 items. [benchmarkheaven](https://benchmarkheaven.com/jev-models) [benchmarkheaven](https://benchmarkheaven.com/jev-models/methodology)
- **Noul balance:** the 74 noul tasks are 47% "yes" (strands-decider). [github](https://github.com/strands-labs/strands-decider/blob/main/evaluation/jevbench.md)
- **Option order matters:** a 4B model scored 72% vs 21% on answer-judging items when yes/no option order was reversed. [github](https://github.com/fstandhartinger/jevbench/blob/main/RESULTS-v1.2.md) [github](https://github.com/fstandhartinger/jevbench/blob/main/README.md) Your permutation-invariant layout is a real asset.

**Per-tier numbers for small systems (public-231):**

| System | Params | Easy (48) | Standard (72) | Hard (111) | Overall | Source type |
|---|---|---|---|---|---|---|
| MayaZ M1 | 17M | .729 (35) | .444 (32) | .288 (32) | .429 (99) | your dossier |
| Laya | 421M | .958 (46) | .694 (50) | .351 (39) | .584 (135) | maintainer per-task data | [github](https://github.com/strands-labs/strands-decider/blob/main/evaluation/jevbench.md)
| jeff | 400M | 1.000 | .750 | .387 | .628 | maintainer per-task data | [github](https://github.com/strands-labs/strands-decider/blob/main/evaluation/jevbench.md)
| TDE general v0.1 | 150M | 1.000 | .611 | .342 | ~.563 (implied) | self-reported | [huggingface](https://huggingface.co/tdelab/tde-general-v0.1)
| TDE-large v0.1 | 395M | 48/48 | 56/72 | 41/111 | ~.628 (implied) | self-reported | [huggingface](https://huggingface.co/tdelab/tde-general-large-v0.1)
| Phocinae-Largha v1.1 | 144M | n/a | n/a | n/a | .5455 (126) | self-reported (v0.1.0 was .5108) | [github](https://github.com/Phocinae/Phocinae-Largha-150M-v1/releases/tag/v0.1.0) [huggingface](https://huggingface.co/Phocinae/Phocinae-Largha-150M-v1)
| tachyone-en v0.5.0 | unknown | .500 | .361 | .288 | .355 | self-reported | [github](https://github.com/munod/tachyone/issues/3)
| Kev-4B | 4B | n/a | n/a | .541 | .758 | self-reported |

**Laya hard-family profile (maintainer data):** routing_hard .200, adversarial .667, long_policy .211, multi_hop .333, trap .000, judge_hard .412, temporal_numeric .333. [github](https://github.com/strands-labs/strands-decider/blob/main/evaluation/jevbench.md)

**Laya vs M1 gap decomposition and my reachable estimates at 17M.** Estimates are mine; gains are not additive.

| Tier | n | M1 | Laya | Gap (items) | Reachable at 17M | Main interventions | Items affected |
|---|---|---|---|---|---|---|---|
| Easy | 48 | .729 (35) | .958 (46) | +11 | .92–.98 (44–47) | failure audit, easy-family coverage data, option-visibility fix, noul prior fix | ~13 current misses |
| Standard | 72 | .444 (32) | .694 (50) | +18 | .58–.68 (42–49) | Kev-4B KD, adequacy/NLI judgement data, noul prior fix, lr/batch | 40 current misses, 24 of them in adequacy/policy |
| Hard | 111 | .288 (32) | .351 (39) | +7 | .32–.37 (36–41) | select-then-read @1,024, MuSiQue/DocNLI, KD with privileged teacher context | 53 over-budget items; judge_hard 17 |
| **Total** | 231 | .429 (99) | .584 (135) | +36 | **.53–.59 (122–137), central ≈ .56 (130)** | | target = 139 |

**What this means.** Every system on the board except tachyone scores ≥0.958 on easy, so M1's 13 easy misses are almost certainly a pipeline or coverage defect, not a capacity limit. Fix them first. The standard tier is where a 17M model must punch above its weight: 53/72 is needed if hard reaches only 0.36. That is jeff/TDE-large territory, which is why 0.60 is a stretch.

### 2. Long context within 17M on CPU

**Evidence:**
- **Ettin pretraining length:** Weller et al.'s Ettin paper ("Seq vs Seq", arXiv 2507.11412, ICLR 2026) states that during the 250B-token mid-training phase "We update the data length to be up to 8000 tokens and RoPE parameters to 160k (for global and local layers)". The 17M backbone has therefore already seen 8k positions, and no RoPE surgery is needed.
- **Pooling:** in the Ettin reranker ablation, CLS pooling beat mean pooling even though only every third layer is global. [huggingface](https://huggingface.co/blog/ettin-reranker)
- **Strands bug worth checking in M1:** the state was tokenised before the question, leaving only 8 tokens, so "The model was picking among options it could not see." [github](https://github.com/strands-labs/strands-decider/blob/main/evaluation/jevbench.md) [github](https://github.com/strands-labs/strands-decider/blob/main/evaluation/jevbench.md) M1's wide-K error rise under head+tail is consistent with options being squeezed. Audit what share of K≥24 items have every option fully visible.
- **Option crowding:** Laya's own guidance is to keep a choice question to ~20 options, because options share a fixed head budget. [ollama](https://ollama.com/library/laya)

**Memory arithmetic (my calculation).** Basis: fp32, H=256, 4 heads, FFN in 768 / out 384, 3 global + 4 local layers. Weights are ~17M×4 B ≈ 68 MB, of which the 50,368×256 embedding is ~52 MB. The non-embedding body is only ~3.9M params.

| Positions | Hidden + QKV + FFN activations | Dense attention scores per layer (4·L²·4 B) | Peak RSS, naive HF-style ONNX export | Peak RSS, chunked global (Cq=256) + banded local (384 keys) |
|---|---|---|---|---|
| 512 | ~8 MB | 4.2 MB | ~140 MB | ~135 MB |
| 1,024 | ~16 MB | 16.8 MB | ~170 MB | ~145 MB |
| 2,048 | ~32 MB | 67 MB | ~280–320 MB (risky with softmax copy) | ~170 MB |
| 4,096 | ~64 MB | 268 MB | >600 MB (fails) | ~220 MB |

The naive figures assume the local layers are also exported as dense masked attention, which is the usual ModernBERT export behaviour (unverified for your exporter), plus ~50 MB of ORT overhead.

**Latency (my estimate, FLOP-ratio based).** Per-forward FLOPs are ≈5.1 GFLOP at 512, ≈11.7 at 1,024, ≈30 at 2,048 and ≈86 at 4,096. That is **2.3×, 5.9× and 17× your measured 512-token latency**. At 0.1 vCPU I'd expect ~2–4 GFLOP/s sustained, i.e. ~1.5–2.5 s at 512, ~3–6 s at 1,024, ~8–15 s at 2,048 and ~25–40 s at 4,096. Calibrate these against your actual 512 timing.

Two points limit the cost:
- Only 53/231 items (23%) exceed 512, so mean latency rises far less than p95.
- In v1.2 the Speed axis was "the serial 242-decision standard+judge run", which excludes the hard tier. The maintainer also measures on its own CPU, not your 0.1-vCPU host.
- **Do not int8-quantize as a fix:** the Phocinae ONNX export rejected dynamic int8 because it "changed 6–7 of 14 test decisions" on a small deep encoder. [huggingface](https://huggingface.co/ahmadw/Phocinae-Largha-150M-v1-ONNX)

**Options compared:**
- **(a) 2,048–4,096 positions with banded local + query-chunked global attention.** Feasible at 2,048, and 4,096 only with chunking. Expected gain: +1 to +5 items, low confidence. The 2B evidence says the context curve is flat beyond ~3k, and long_policy stays near chance even with the whole document in context. [github](https://github.com/strands-labs/strands-decider/blob/main/evaluation/jevbench.md) [github](https://github.com/strands-labs/strands-decider/blob/main/evaluation/jevbench.md)
- **(b) Length curriculum.** Fine-tune at 512, then 1,024, then 2,048 on long-state public data (DocNLI premises, MuSiQue paragraphs, HelpSteer2 long responses). This is required if you adopt (a) or (c). In the Strands run, MuSiQue rows moved multi_hop from 0.333 to 0.500 at 2B. [github](https://github.com/strands-labs/strands-decider/blob/main/evaluation/jevbench.md) [github](https://github.com/strands-labs/strands-decider/blob/main/evaluation/jevbench.md)
- **(c) Retrieve-then-decide (recommended).** Select by BM25 over sentences, using the question plus all option texts as the query. Keep the first 64 state tokens (title and headers), then pack the top sentences **in original order** up to a 1,024-token state budget. Reserve the question and options first. Apply the same selection to every training item longer than the budget. Do not use the encoder's own embeddings for retrieval at deployment, because embedding a 3.5k-token state costs as much as reading it. Expected gain: +2 to +5 items, low-to-medium confidence.
- **(d) Sliding-window MIL.** Split into W windows of 512 tokens, each with the question and options, and combine as `s_k = τ·log Σ_w exp(s_{k,w}/τ)` with τ≈1. It keeps permutation invariance and bounds memory, but costs W×512 (~8× for the 3,513-token max). It only helps "one clause decides" items, not multi-condition combinations. Use it only as an ablation.
- **(e) Why head+tail failed.** It keeps the same ~35% coverage as head-only, so no extra evidence reaches the model on documents where the deciding clause sits mid-document. It also creates a discontinuity the model never trained on, and it probably squeezed wide-K option lists (wide-K error +4). The fix is query-conditioned selection used identically in training and inference, not a different fixed crop.

### 3. Distillation and the 17M ceiling

- **Teachers at $0:**
  - **Kev-4B** (Apache-2.0, frozen Qwen3.5-4B + rank-16 LoRA, T=2.41 calibration, 8,192 validated context): 0.758 public-231, hard 0.541, self-reported. Kev lists L40S/H100/Mac as targets, not T4. [github](https://github.com/jaredpalmer/kev) [huggingface](https://huggingface.co/jaredpalmer/kev-4b) The Gated-DeltaNet kernels on Turing are **unverified**, so test before committing.
  - **Kev-0.8B:** 60.2% public in LangWatch's run. [langwatch](https://langwatch.ai/compare/jev-benchmark) It fits a T4 trivially and already sits above the target.
  - **Laya:** too weak to be the main teacher (0.584, 512 context, overconfident). [github](https://github.com/fstandhartinger/jevbench/blob/main/RESULTS-v1.2.md) [runware](https://runware.ai/blog/jev-laya-and-the-emerging-role-of-decision-models)
  - **JevOne/Xor (35B and 26B MoE):** do not fit 2×T4 at bf16. Skip them.
- **Privileged-context distillation (recommended).** The teacher reads the full state (≤8k tokens) while the student reads the packed 1,024 view. The soft target then carries information the student's truncated view lacks.
- **Literature on distillation method:**
  - In the TinyBERT ablation (Jiao et al., Findings of EMNLP 2020), task-specific distillation and data augmentation are the parts that matter. On the MNLI/MRPC/CoLA dev subset average, removing augmentation drops 75.6 to 68.4, removing task-specific distillation gives 68.5, and removing general distillation gives 72.5.
  - MiniLM (Wang et al., NeurIPS 2020) reports that its 6-layer, 768-hidden student is "2.0× faster, while retaining more than 99% accuracy on SQuAD 2.0 and several GLUE benchmark tasks". Its smaller 6×384 student does not reach that level (81.9 average). The often-quoted 82.2 MNLI-m for a 6×384 MiniLMv2 comes from an ablation table, not the main result.
  - Intermediate-layer or attention distillation needs a teacher with compatible structure. Your 68M Ettin teacher qualifies (same family, 19 layers × 512); Kev does not. Spend effort on logit KD from Kev plus a small attention-relation term from the 68M teacher only if budget remains.
- **Ceiling estimate (mine).** 17M retains roughly 90% of a much larger teacher's quality on in-domain tasks (Ettin reranker 91%). Kev-4B targets on public-train-split data are mostly out-of-distribution for JevBench. Together these suggest a 17M student lands around 0.55–0.58 on public-231, not 0.68.
- **Data cap.** I recommend counting distillation-only items against the 50k cap and reallocating within it (see the counts below).

### 4. Closing the noul/judgement gap

- **The problem.** M1's noul balanced accuracy is 0.442, below the 0.5 chance level. That is a bias problem before it is a capability problem. On 74 items (47% yes), moving to Laya's 0.591 is worth ~+11 items.
- **Evidence that targeted judgement data works.** Strands' adequacy rows cut the "yes" rate from 68% to 55%. Adequacy rose from 7 to 9 of 12 and judge_hard from 7 to 10 of 17. [github](https://github.com/strands-labs/strands-decider/blob/main/evaluation/jevbench.md)
- **Data (train splits only).** BoolQ, MNLI/WANLI/ANLI (entail vs not), DocNLI (long premises), PAWS (already in use), and HelpSteer2 (CC-BY-4.0) binarised as "is this response adequate". UltraFeedback (MIT) carries GPT-4 annotations; check its terms before use. [github](https://github.com/lmmlzn/Awesome-LLMs-Datasets) I did not verify licences for JudgeLM, PandaLM or Prometheus data.
- **Inference-time fix (zero GPU cost).** Apply per-template logit adjustment on noul: `s_yes' = s_yes − β·log(π̂_yes/π̂_no)`. Fit π̂ and β on the proxy dev set only, never on JevBench. Also fit a per-K temperature for calibration.

### 5. Seed stability and leak-free selection

- **Model soups.** Greedy soups pick only checkpoints that do not reduce held-out accuracy. In Wortsman et al., the best single CLIP ViT-B/32 scored 80.38%, the uniform soup of 72 scored 79.97%, and the greedy soup scored 81.03%. [ultralytics](https://www.ultralytics.com/glossary/model-soups) Souping requires a shared basin, so **use the same head-init seed across soup members and vary only data order and dropout**. [mlr](https://proceedings.mlr.press/v162/wortsman22a.html) That stays within "fresh backbone + new head" per candidate; the averaging is post-hoc.
- **Stabilising lr 2e-4:**
  - raise the effective batch to 512–1,024 via accumulation (as in the Ettin reranker recipe)
  - 10% warmup
  - head lr 5–10× the encoder lr
  - LLRD 0.9
  - EMA (decay 0.999) of weights for evaluation
- **Selection without JevBench:**
  - Build a frozen ~1,500-item proxy dev set from public validation/test splits, mirroring easy intents, the six standard families, noul judgement, long-state NLI and multi-hop.
  - Pre-register the selection metric.
  - Read JevBench once per finalist.
  - Disclose as the board does for "benchmark-directed development" entrants (e.g., metask-jev-4b, Hopper). [benchmarkheaven](https://benchmarkheaven.com/jev-models/v1.4.2.2)

### 6. Loss and data specification

```
t_i = λ_g·g_i + λ_K·p_Kev,i + λ_M·softmax(z_68M,i / 2)      λ = (0.4, 0.4, 0.2)
L   = − Σ_i w_i Σ_k t_ik · log softmax(s_i)_k                 (soft CE only; w_i = 1, long items 1.5)
p_Kev uses Kev's shipped temperature (T=2.41); ablate τ ∈ {1, 2} on its logits.
Noul inference: s_yes' = s_yes − β·log(π̂_yes/π̂_no), β∈[0,1] fit on proxy dev.
```

**50k allocation (counts are mine):**

| Bucket | Items | Sources |
|---|---|---|
| Noul / judgement | 14k | BoolQ 3k, MNLI/WANLI/ANLI 5k, HelpSteer2 adequacy 2.5k, DocNLI 2k, PAWS 1.5k |
| Choice routing / intent / easy-tier | 12k | |
| Score / ordinal | 6k | HelpSteer2 attributes, SST-5-style |
| Long-state (>512 tokens), curriculum | 8k | DocNLI, MuSiQue train |
| Extraction / tool selection | 5k | |
| Noise views + injection wordings | 5k | existing levers |

**Teacher labelling cost (estimate).** Kev-4B over a ~60k candidate pool from which 50k is selected by teacher entropy plus diversity: ~3–5 T4 GPU-hours.

### 7. Five-week plan (~10 GPU-h per week)

Expected gains are in items out of 231 and are not additive.

| Week | Experiment | Cost | Expected gain | Confidence |
|---|---|---|---|---|
| 1 | Build proxy dev set; audit M1 option visibility and render; tag easy/standard misses by category (diagnostic only) | CPU | — | — |
| 1 | Noul template logit adjustment and per-K temperature (post-hoc) | 0 | +3 to +8 | medium |
| 1 | Kev-4B smoke test on T4 → label pool (fallback: Kev-0.8B) | 4–5 GPU-h | — | — |
| 2 | Gen A: data reallocation (easy and judgement buckets), 2 recipes × 4 seeds | 1.1 GPU-h | +6 to +12 | medium-high |
| 2 | Gen B: KD teacher swap (68M vs Kev vs mix), 2 × 4 | 1.1 GPU-h | +5 to +10 | medium |
| 3 | Gen C: select-then-read @1,024 vs 512 (trained-in), 2 × 4 | ~2 GPU-h | +2 to +5 | low-medium |
| 3 | Gen D: 2,048 chunked attention + curriculum, 1 × 4 | ~3 GPU-h | +1 to +5 (overlaps C) | low |
| 4 | Gen E: lr 2e-4 + batch 1,024 + warmup + EMA, 2 × 4 | 1.5 GPU-h | +3 to +8 | medium-low |
| 4–5 | Final recipe × 8 seeds → greedy soup; ONNX export, RSS/latency test; one JevBench read | 2 GPU-h | +1 to +3 (soup) | medium |

**Forecast.** The central estimate is ≈130/231 (0.56) as a soup or multi-seed mean, with an 80% interval of 0.53–0.59. P(≥0.60) ≈ 20–25%.

**What would change it.** The backbone constraint is the binding one. V1 68M beat V1 17M by +7.4 points under the same recipe, so 68M with this recipe plausibly reaches 0.60–0.65. 68M fp32 weights are ~275 MB, which is tight but likely under 400 MB at ≤1,024 positions; that is my estimate and unverified. A 17M shortlister + 68M decider cascade is the other route.

## Recommendations

1. First, fix what isn't about capacity: the 13 easy misses, option visibility, and the below-chance noul bias. This is about a quarter of the needed +40 items, at almost no GPU cost.
2. Replace the 68M teacher with Kev-4B (or Kev-0.8B), and give the teacher the full state as privileged context.
3. Adopt select-then-read at 1,024 positions as the long-context design. Treat 2,048 chunked attention as an ablation, not the mainline.
4. Retest lr 2e-4 at a 1,024 effective batch with EMA. Ship a greedy soup of same-head-init seeds.
5. Pre-register the proxy dev set and read JevBench once. Report the mean with its ±6-point 95% interval, and expect 0.56 rather than 0.60.

## Caveats

- **Not verified:**
  - The definition of "setting C".
  - JevBench v1.3/v1.4 per-type composition beyond the 139/74/18 split (which comes from a third-party dry run).
  - Per-type (noul) accuracy for Laya; 0.591 is from your dossier.
  - Phocinae and TDE per-family numbers.
  - Licences for CLINC/BANKING77/MASSIVE (still unverified). MuSiQue is CC BY 4.0 per the StonyBrookNLP/musique README ("MuSiQue is distributed under a CC BY 4.0 License"), with a warning that some dev/test single-hop questions may appear in seed-dataset training sets. DocNLI is BSD-3-Clause per the salesforce/DocNLI repo, which was archived read-only on May 1, 2025.
  - Kev on T4 kernels.
- **Self-reported:** Kev, Phocinae, TDE, tachyone and Strands figures. LangWatch figures are third-party runs.
- **My own calculations:** all latency and RSS numbers and all reachable-accuracy estimates. Validate them with a 1-hour ONNX microbenchmark at 512/1,024/2,048 before committing GPU time.
- **Error-taxonomy risk:** using public-item error categories to choose public training data is benchmark-directed development, even without training on items. Disclose it.