# Jev (TypeSafe System One) Forensic Teardown + "Maya" Build Blueprint

Jev is best explained as a pretrained causal transformer that only runs prefill. It reads the shared state once, gives each question its own isolated branch, and ends in a numeric readout over option slots or option boundaries. It does not decode. Its high-cardinality edge comes from giving every question its own large token budget (32k tokens for state plus the longest question), not from a clever head. [typesafe](https://docs.typesafe.ai/models) Measured independently, its Banking77 accuracy on the full 77-way task is 0.76–0.79; the 0.87 figure is a 72-label, 100-example slice. [github +2](https://github.com/AbdelStark/jev-benchmarks/blob/main/results/reports/btzsc-pilot-v1.md) A 17M–68M Ettin model on CPU will not match Jev zero-shot. It can match Laya-class models on ≤20 options and narrow the gap above that if you copy the five structural tricks in §4.

## TL;DR
- **Architecture.** TypeSafe discloses three things: a "new model architecture", a "parallel sampler" and RLCD training on 100% synthetic data. [typesafe](https://typesafe.ai/blog/introducing-system-one-models-and-jev) Black-box probing by Archer Hume ("Jev's Architecture Unmasked", archerhume.com, 17 Sep 2026: "I probed Jev with 10,000 API calls to work out roughly how it's built") shows four behaviours: prefill only, shared state read once, questions isolated from each other, and options that interact listwise. The flat latency curve follows from that design: TypeSafe's server time is ~86 ms for 1 question and ~81 ms for 50 questions. A sparse-MoE backbone is still only an inference.
- **Cardinality and calibration.** Jev does not starve options because there is no shared ~192/256-token option budget. Each branch gets up to a 32k context, and above 255 options the API returns `400 Too many choices.` Jev's calibration depends heavily on the task: measured ECE ranges from 0.023 (Arize, RAGTruth) to 0.351 (AbdelStark, DAIR Emotion). Its `confidence` field is the arithmetic summary (p_max − 1/n)/(1 − 1/n), not a learned correctness estimate. [github](https://github.com/typesafe-ai/system-one-adapter-python/blob/fb52b1030b7fc1f4f1cf39910afa5da54f9835e3/src/system_one_adapter/_utils/confidence_metrics.py) [typesafe](https://docs.typesafe.ai/confidence)
- **Maya recipe.** Build on Ettin with five pieces: (1) encode the state once and give questions block-isolated branches; (2) use a parallel option layout with shared position ids, plus a small permutation-equivariant listwise layer; (3) read out with a pointer/bilinear head at option boundaries; (4) shortlist then rerank above ~20–30 options; (5) train with proper-scoring loss and soft distillation, fit per-(type, cardinality) temperatures, and ship weight-only INT8 (MatMulNBits). Never use dynamic per-channel INT8: it collapsed Laya to 32% agreement. [github](https://github.com/NandhaKishorM/laya)

---

## Key Findings

### Evidence classes used throughout
- **(a) TypeSafe claims.** These come from the launch blog, docs.typesafe.ai, and statements to TechCrunch, the FT and the WSJ.
- **(b) Independently measured.** Sources: AbdelStark/jev-benchmarks, nibzard/decision-model-benchmark, harrymunro/jev-laya-benchmark, the LiteLLM blog, Arize, the METResearchGroup PR #23, the laya repo issues, the Decision Index and JevBench.
- **(c) Community inference.** Sources: Archer Hume's "Jev's Architecture Unmasked", the Kev/OpenJev/JevOne reproductions, and secondary explainers.

---

## 1. Jev architectural anatomy

### 1.1 What TypeSafe itself says — class (a)
| Item | TypeSafe statement |
|---|---|
| Stack | "a new model architecture, parallel sampler for maximum efficiency, and training method we call Reinforcement Learning for Calibrated Decisions (RLCD)" (launch post, Diogo Almeida) [modal](https://modal.com/blog/typesafeai-case-study) [typesafe](https://typesafe.ai/blog/introducing-system-one-models-and-jev) |
| Sampling | "Jev outputs all probabilities in parallel instead of autoregressively generating by token" [typesafe](https://typesafe.ai/blog/introducing-system-one-models-and-jev) [archerhume](https://archerhume.com/posts/jevs-architecture-unmasked/) |
| Type safety | Schema matching is "mathematically impossible" to violate. TypeSafe's hallucination number is "not empirical" [typesafe +2](https://typesafe.ai/blog/introducing-system-one-models-and-jev) |
| Training data | Exclusively synthetic. The FT reports TypeSafe used "open-weight models and computer-generated synthetic data". TechCrunch: "outside observers suspect [it] is built on top of an open-weight LLM", and Almeida is "tight-lipped" [dealroom](https://dealroom.co/news/157162-what-is-jev-typesafe-ais-decision-model-for-software/) [TechCrunch](https://techcrunch.com/2026/09/18/a-new-kind-of-ai-model-from-a-chatgpt-inventor-is-thrilling-developers/) |
| Paper | **Not verified.** No TypeSafe statement that an academic paper is planned was found. Secondary sources note none is published ("TypeSafe hasn't published a paper either"). The launch post only promises "reasons we will get into in the future" [flaviocopes](https://flaviocopes.com/jev/) [typesafe](https://typesafe.ai/blog/introducing-system-one-models-and-jev) |
| Weights/params | Not disclosed. Hosted only [flaviocopes +2](https://flaviocopes.com/jev/) |
| Model ids | `jev-1.13.0`. The aliases `jev-latest` and `jev-preview` resolve to it [getmaxim](https://www.getmaxim.ai/articles/what-is-jev-system-one-model/) [cellcog](https://cellcog.ai/blog/jev-typesafe-decision-model/) |
| Cardinality | "Jev supports a cardinality up to 255. For the higher cardinality choices, we do a 2 stage-system of scoring independently then making an explicit choice" (Wikiracing demo) [typesafe](https://typesafe.ai/blog/introducing-system-one-models-and-jev) |
| Price | $0.042 / 1M input tokens. Output is "FREE (too cheap to meter)" [typesafe](https://typesafe.ai/blog/introducing-system-one-models-and-jev) [thenextweb](https://thenextweb.com/news/typesafe-jev-decision-model-vercel-fastest-adopted) |
| Latency | "End-to-end response time is 70ms-500ms", "40x-200x faster" on System One-shaped queries [typesafe +2](https://typesafe.ai/blog/introducing-system-one-models-and-jev) |
| Workflow evals | 193.6× faster, 444.6× cheaper (0.114 s vs 8.566 s; $0.000081 vs $0.013880). Accuracy is 67.8% vs 67.9% for GPT-5.6 Terra, scored against a reference made from the average of GPT-6 Astra and Fable 5.1. TypeSafe itself says these "are on the higher end of real world gains" and that "some bias could exist" [getmaxim +4](https://www.getmaxim.ai/articles/what-is-jev-system-one-model/) |
| Doom demo | 10 queries/sec ≈ "~$7/hour", run on structured text state, not images [typesafe](https://typesafe.ai/blog/introducing-system-one-models-and-jev) |
| Throughput | Almeida told the WSJ on 28 Sep, "We were at a trillion tokens per day about a week ago" (per progressiverobot.com and IT之家's write-up of the WSJ story). a16z's 9 Oct post uses a different metric: Jev is the "fastest growing model we've ever seen - reaching 1 trillion tokens generated in merely 3 days post launch". Modal runs a TypeSafe customer quote: "Modal served 1 trillion tokens for Jev within three days of launch." These metrics differ |
| Limits (docs.typesafe.ai/models) | 64k tokens per request; 32k for state plus the longest question. Rate limits are currently 100K tokens/s and 80 requests/s, "adjusting dynamically". Earlier snapshots of the same page showed 250,000 tokens/s and 1,200 requests/min. The limits have changed, so pin your own measurements [typesafe +2](https://docs.typesafe.ai/models) |
| Score levels | Up to 10 levels per Score question (docs/primitives/score) [typesafe](https://docs.typesafe.ai/primitives/score) |

### 1.2 API contract (structural)
```json
POST https://api.typesafe.ai/v1/systemone
{
  "model": "jev-latest",
  "state": "<string | object | array>",
  "questions": {
    "<id>": {"type": "choice", "instructions": "...", "criteria": {"key": "description", "...": "..."}},   // ≤255 options
    "<id>": {"type": "score",  "instructions": "...", "criteria": ["level0", "...", "level≤9"]},          // ≤10 levels
    "<id>": {"type": "noul",   "instructions": "..."}                                                      // P(yes)
  }
}
```
- **Response.** For each question: the chosen key or score, the full probability map, and `confidence` (Choice and Score only). It also returns `usage` input and output tokens. [typesafe](https://docs.typesafe.ai/primitives/score) [typesafe](https://docs.typesafe.ai/confidence)
- **`output_tokens` is a billing figure computed from the serialised response, not a count of generated tokens.** Hume found it scales with question-id length, and docs say question ids are "not sent to the underlying model". A 255-option response bills 2,714 output tokens. A 200-option question (1,911 output tokens) returned as fast as a 2-option one. [archerhume](https://archerhume.com/posts/jevs-architecture-unmasked/)
- **Token accounting is additive.** One minimal noul question costs 268 input tokens and two cost 276. Per token, question text costs roughly 2× as much server time as state text. [archerhume](https://archerhume.com/posts/jevs-architecture-unmasked/)

### 1.3 Inferred architecture — class (c), Archer Hume ("Jev's Architecture Unmasked", 17 Sep 2026, 10,000 API calls, jev-1.13.0, one region)
| Component | Evidence | Confidence |
|---|---|---|
| **Prefill-only, numeric readout** (z = Wh + b, softmax over K option slots, or a pointer scorer) | Launch statement; output tokens decoupled from latency [archerhume](https://archerhume.com/posts/jevs-architecture-unmasked/) | High |
| **Shared state, isolated question branches** (prefix KV plus per-question suffixes, Hydragen/DeFT-style) | "Secret" in a sibling question gives p=0.00, in the state p=0.90–0.92 (5 repeats). A 23k-token state plus 5,000 questions fits under the 65,536 request cap. Up to ~1,500 questions per request observed [pasqualepillitteri](https://pasqualepillitteri.it/en/news/17263/typesafe-jev-open-source-clones-free-rtx-3090) [archerhume](https://archerhume.com/posts/jevs-architecture-unmasked/) | High (behavioural); the exact mask is unknown |
| **Causal decoder backbone** | MMLU-Pro 84.6% on a 1,200-question sample implies frontier-scale pretraining, and every model at that scale is a causal decoder. Hume: the experiments "can't tell a causal decoder from a bidirectional encoder" [medium](https://medium.com/@sayedebad.777/jev-explained-the-ai-model-that-decides-instead-of-writing-77e896f35fcc) [archerhume](https://archerhume.com/posts/jevs-architecture-unmasked/) | Medium |
| **Listwise options (options interact)** | Appending an irrelevant 5th option shifted log-odds by −0.28 (95% CI −0.36 to −0.19, 10 blocks). Reference card placed first/middle/last in the option list: 12/16, 11/16, 16/16 correct; in the state: 48/48 [archerhume](https://archerhume.com/posts/jevs-architecture-unmasked/) | Medium–high |
| **Pointer vs fixed 256-slot head** | 255 = 2⁸−1 suggests a 256-slot head, but the cap is enforced by request validation. A copied answer scored 1.00 at every position across 200 options with no spill to neighbours, which suggests a pointer. "Neither result is decisive" [archerhume](https://archerhume.com/posts/jevs-architecture-unmasked/) | Unresolved |
| **Unforgeable option boundaries** | Injected fake options never displaced real ones. This points to reserved tokens or structural markers [archerhume](https://archerhume.com/posts/jevs-architecture-unmasked/) | Medium |
| **Tokenizer** | Matches none of 192 public tokenizers across 415 probes. Closest is Qwen at 348/415, and it tracks o200k closely, with every digit split [archerhume](https://archerhume.com/posts/jevs-architecture-unmasked/) | Measured |
| **Sparse MoE backbone** | ~30k tokens in ~160 ms. Hume estimates a dense 70B would take ~1 s on 8×H100, whereas a MoE with ~10B active fits [pasqualepillitteri](https://pasqualepillitteri.it/en/news/17263/typesafe-jev-open-source-clones-free-rtx-3090) [archerhume](https://archerhume.com/posts/jevs-architecture-unmasked/) | **Low (inferred only)** |
| **Nondeterminism** | Small differences between identical repeats and duplicate questions [archerhume](https://archerhume.com/posts/jevs-architecture-unmasked/) | Measured |

**Reproductions that implement this inference.**
- **Kev-0.5B** (Jared Palmer): a LoRA adapter (r=16, α=32, 35 MB) plus a pointer head on frozen Qwen2.5-0.5B, using a block-causal mask in one prefill. [huggingface +2](https://huggingface.co/jaredpalmer/kev-0.5b) Results:
  - Held-out accuracy 0.799. ECE 0.065, falling to 0.031 after temperature scaling with T=1.47. [github](https://github.com/jaredpalmer/kev/releases)
  - Packed vs separate questions: max Δp 3.7e-6. [github](https://github.com/jaredpalmer/kev/releases)
  - Kev-8B scored 79.6% out of domain vs Jev 85.7%; [x](https://x.com/jaredpalmer/status/2101715352258232539) Kev-9B scored 0.822 vs 0.857. [github](https://abdelstark.github.io/awesome-typesafe-jev/projects/gh-fstandhartinger-jevbench/)
- **Lumma-fev-0.6b**: the same design ("prefill-only, block-causal branch mask, pointer readout"). [huggingface](https://huggingface.co/FrontiersMind/Lumma-fev-0.6b)
- **SemIf/OpenJev** (TheoLeeCJ): reads single-token option logits from frozen Qwen3-0.6B, MiniCPM5-2B and Qwen3.5-4B in the browser over WebGPU. TypeSafe-subset agreement: 0.407 / 0.637 / 0.845. [github](https://github.com/TheoLeeCJ/SemIf-OpenJev) [ai-tldr](https://ai-tldr.dev/tools/semif/)
- **JevOne and Xor** (Juspay): Qwen3.6-35B-A3B MoE (35B total, ~3B active). They read single-token candidates and average forward and reverse option order. Xor 1.2 self-ran public JEVBench at 0.9070 accuracy, Brier 0.179, ECE 0.0733. [huggingface](https://huggingface.co/juspay/jev-one) [huggingface](https://huggingface.co/juspay/xor)

### 1.4 Option starvation: why Jev holds at high cardinality and Laya collapses
- **Laya's mechanism (measured).** Options share a fixed `head_max_len`: 192 tokens on English, 256 on multilingual/typed-decisions. For 77 options that leaves `(256 − 16) // 77` ≈ 3 tokens per label. Accuracy is 0.425 on both base checkpoints and 0.492 on typed-decisions. Identical scores across checkpoints are the signature of a ceiling, not noise. [github +4](https://github.com/NandhaKishorM/laya/blob/main/BENCHMARKS.md)
- **Jev's mechanism (observed and inferred).** There is no shared small option budget. Each branch (state plus one question) can use up to 32k tokens, so a 255-option list with full descriptions fits in its own span. nibzard measured 100% accuracy up to N=255 on a code-word task. The API returns `400 Too many choices.` at 256, 384 and 512, and latency stays flat from 2 to 255 options. [github](https://github.com/nibzard/decision-model-benchmark) [typesafe](https://docs.typesafe.ai/models) Above 255, TypeSafe itself uses two stages (independent scoring, then an explicit choice). [typesafe](https://typesafe.ai/blog/introducing-system-one-models-and-jev)
- **No bi-encoder first stage has been detected inside a single Jev call.** The listwise interaction evidence argues against independent shortlisting within a question.

**Banking77: the "0.87" needs context (class b).**
| Measurement | Labels / n | Jev accuracy |
|---|---|---|
| AbdelStark BTZSC pilot | 72 labels, 100 examples | 0.870 (macro-F1 0.857) [github](https://github.com/AbdelStark/jev-benchmarks/blob/main/results/reports/btzsc-pilot-v1.md) |
| nibzard S1 | 77-way | 76.3% [github](https://github.com/nibzard/decision-model-benchmark) |
| laya issue #102 (direct Jev call, 2,500 items) | 77 | 77.8% [github](https://github.com/NandhaKishorM/laya/issues/102) |
| jevai.tools | 77 | 79% [jevai](https://jevai.tools/blog/jev-benchmark) |

**Interpretation.** On full 77-way Banking77, Jev is a ~0.77 model. The 0.870 number comes from a smaller, easier 72-label slice, and Laya's model card compares it against its own 77-label run. [huggingface](https://huggingface.co/convaiinnovations/laya) Jev still clearly beats every small encoder:

| Model | Banking77 accuracy |
|---|---|
| GLiNER2.5 | 0.610 [github](https://github.com/AbdelStark/jev-benchmarks/blob/main/results/reports/btzsc-pilot-v1.md) |
| Laya, default | 0.425 [medium](https://medium.com/@visrow/what-is-laya-laya-vs-jev-with-live-demo-42c2ab494e02) |
| Laya, `head_max_len=512` | 54.3% [github](https://github.com/NandhaKishorM/laya/issues/102) |
| Laya, shortlist | 60.8% [github](https://github.com/NandhaKishorM/laya/issues/102) |
| Laya, `predict_tournament` | 0.610 [github](https://github.com/NandhaKishorM/laya/pull/950) |

### 1.5 Batching and latency profile
| Source | Condition | Result |
|---|---|---|
| harrymunro/jev-laya-benchmark | 1 question / 50 questions, one request | **136 ms (≈50 ms network) / 170 ms**; Laya 421M on M3 Pro: 42 ms / 1,002 ms [github](https://github.com/harrymunro/jev-laya-benchmark) |
| Hume, server-reported upstream time | 1 / 50 / 100 / 500 / 1,500 questions, short state | median 86.5 / 81 / 82 / 181 / 610 ms [archerhume](https://archerhume.com/posts/jevs-architecture-unmasked/) |
| Hume, state length, 1 question | 360 → 29,835 tokens | median 57.5 → 218 ms [archerhume](https://archerhume.com/posts/jevs-architecture-unmasked/) |
| METResearchGroup PR #23 | batch 1 / 20 posts | request p50 127.8 / 136.0 ms; per-post 127.8 → 6.8 ms (3.9 ms at 40). F1 fell 0.752 → 0.635 at batch 40 [github](https://github.com/METResearchGroup/mind_technology_lab_experiments/pull/23) |
| LiteLLM auto-router | 240 calls | p50 126.81 ms, p95 231.16 ms, max 401.26 ms [litellm](https://docs.litellm.ai/blog/jev-auto-router-benchmark) |
| AbdelStark (from France) | 1 question | p50 236.3–255.9 ms [github](https://github.com/AbdelStark/jev-benchmarks/blob/main/results/reports/btzsc-pilot-v1.md) [github](https://github.com/AbdelStark/jev-benchmarks/blob/main/results/reports/btzsc-pilot-v1.md) |
| nibzard | 2–255 options | p50 264–276 ms, flat [github](https://github.com/nibzard/decision-model-benchmark) |
| Arize (RAGTruth) | per decision | 0.08 s [arize](https://arize.com/blog/decision-model-benchmark/) |
| TypeSafe fan-out cookbook | 13 questions in one call vs separate calls | 12.2× cheaper, 10.0× faster (jev-1.12) [kingy](https://kingy.ai/blog/typesafe-jev-review-the-ai-model-that-doesnt-generate-text/) [opentweet](https://opentweet.io/jev/limits) |

**Why it is flat.** Prefill is compute-bound and batched. The state is computed once, and question suffixes are packed as independent work items, so a ~100-question request barely moves server time. [archerhume](https://archerhume.com/posts/jevs-architecture-unmasked/) Beyond that, time grows roughly linearly with question tokens. No decode loop and no long-lived KV cache are needed.

Hume's measured split is "prefill is 86% of the request": 132 of 153 ms in a reconstructed timeline. [github](https://github.com/dalenguyen/dalenguyen.github.io/pull/254) The "236–276 ms p50" cited on Laya's card [huggingface](https://huggingface.co/convaiinnovations/laya) comes from EU-origin clients and includes the network. [github](https://github.com/AbdelStark/jev-benchmarks/blob/main/README.md) [ollaya](https://ollaya.dev/) US-West clients see ~127–136 ms.

A Vercel-specific Jev p95 could not be verified. Vercel publishes live per-model TTFT p50/p95 through its endpoints API, but no Jev figure was retrieved. [vercel +2](https://vercel.com/docs/ai-gateway/models-and-providers/metrics)

---

## 2. Calibration and scoring mechanics

### 2.1 Exact `confidence` formulas — class (a), from docs.typesafe.ai/confidence and system-one-adapter `confidence_metrics.py`
- **Choice:** c = (p_max − 1/n) / (1 − 1/n) = **(n·p_max − 1)/(n − 1)**. Only the top probability counts, so (0.6, 0.3, 0.1) and (0.6, 0.2, 0.2) both give 0.4. For n=1, c=1. [github +2](https://github.com/typesafe-ai/system-one-adapter-python/blob/fb52b1030b7fc1f4f1cf39910afa5da54f9835e3/src/system_one_adapter/_utils/confidence_metrics.py)
- **Score:** c = max(0, 1 − Σᵢ pᵢ·|i − m| / MAD_unif), where m = argmax and MAD_unif = (1/n)·Σᵢ |i − (n−1)/2|. MAD_unif is 2/3 for 3 levels and 1.2 for 5 levels. [github](https://github.com/typesafe-ai/system-one-adapter-python/blob/fb52b1030b7fc1f4f1cf39910afa5da54f9835e3/src/system_one_adapter/_utils/confidence_metrics.py) [typesafe](https://docs.typesafe.ai/confidence)
  - Example: (0, 0.57, 0.43) gives 1 − 0.43/(2/3) ≈ 0.35. [typesafe](https://docs.typesafe.ai/confidence)
- **Score value:** the expected level, Σᵢ i·pᵢ. Example: 0×0 + 1×0.57 + 2×0.43 = 1.43. Different distributions can produce the same score. [typesafe](https://docs.typesafe.ai/primitives/score)
- **Noul:** no `confidence` is returned. Docs suggest |2p − 1|. [typesafe](https://docs.typesafe.ai/confidence)
- **Edge-case bug.** Adapter issue #45 reports that an all-zero probability map comes back as a normal answer with confidence 0.0 and option #1 chosen. On one Banking77 subset, 58 of 70 calls returned all-zero. [github](https://github.com/typesafe-ai/system-one-adapter-python/issues/45)
- **Contrast with Laya.** The brief cites Laya's 1 − H(p)/log K. That formula was **not verified** against Laya source in this research.

Jev's `confidence` is a deterministic summary of the distribution. Calibration, where it exists, lives in the probabilities. Hume recomputed reliability from raw probabilities, not from `confidence`. [archerhume](https://archerhume.com/posts/jevs-architecture-unmasked/)

### 2.2 Jev calibration across tasks — class (b) unless marked
| Source / task | K | Acc | Brier | ECE | Notes |
|---|---|---|---|---|---|
| AbdelStark AG News | 4 | 0.910 | 0.146 | 0.064 | Coverage 0.830 at ≤5% error [github](https://github.com/AbdelStark/jev-benchmarks/blob/main/results/reports/btzsc-pilot-v1.md) |
| AbdelStark Banking77/BTZSC | 72 | 0.870 | 0.179 | **0.054** | Coverage 0.860 [github](https://github.com/AbdelStark/jev-benchmarks/blob/main/results/reports/btzsc-pilot-v1.md) |
| AbdelStark DAIR Emotion | 6 | 0.480 | 0.846 | **0.351** | NLL 5.588; **zero probability on the true label in 16%** of examples; [huggingface](https://huggingface.co/convaiinnovations/laya) mean top-confidence 0.819 [github](https://github.com/AbdelStark/jev-benchmarks/blob/main/results/reports/btzsc-pilot-v1.md) |
| Typed-decisions (published, via Laya card / Winnow) | mixed | 0.727 | 0.148 | 0.144 | Soft acc 0.580; score MAE 0.391 [huggingface +2](https://huggingface.co/convaiinnovations/laya) |
| nibzard forced-uncertainty items | mixed | — | — | **0.246** | Jev admits ignorance on 49.7% vs 97.3–100% for LLMs (LLM ECE 0.039–0.122). This is the "0.246" Laya's card cites [dev](https://dev.to/vishalmysore/what-is-laya-laya-vs-jev-with-live-demo-4j6e) [github](https://github.com/nibzard/decision-model-benchmark) |
| Hume MMLU (10-bin) | 4–10 | — | — | 0.0313 | 990 of 1,200 items fell in the 0.9–1.0 bin [archerhume](https://archerhume.com/posts/jevs-architecture-unmasked/) |
| Decision Index 0.2 / 0.2.1 | 40 benchmarks | — | — | 0.065 / 0.074 | Index score 51.67 / 57.91 [github](https://github.com/jaredpalmer/kev/blob/main/PLAN.md) [hackernoon](https://hackernoon.com/inside-jev-how-decision-models-trade-text-generation-for-typed-calibrated-answers) |
| Arize RAGTruth | 2 | 85.5% | — | 0.023 | [arize](https://arize.com/blog/decision-model-benchmark/) |
| nibzard permutation | 77 | — | — | — | 13% of choices flip under permuted order; the worst LLM flips 37% [github](https://github.com/nibzard/decision-model-benchmark) |

**Reading these numbers.**
- Jev is well calibrated on topic and intent classification at any cardinality (0.054 at 72 labels). [github](https://github.com/AbdelStark/jev-benchmarks/blob/main/results/reports/btzsc-pilot-v1.md)
- It is badly over-confident on subjective or ambiguous label sets (emotion) and on unanswerable items. It assigns exact zeros, which blows up NLL. [github](https://github.com/AbdelStark/jev-benchmarks/blob/main/results/reports/btzsc-pilot-v1.md) [github](https://github.com/nibzard/decision-model-benchmark)
- There is no clean monotone relation with cardinality. Task ambiguity dominates.
- The "Jev ECE 0.246 vs Laya 0.081" headline compares different tasks. Laya's 0.081 comes after per-(type, option-count) temperature fitting on held-out data. Laya's raw ECE is 0.466 (base) or 0.213 (typed-decisions). [dev +2](https://dev.to/vishalmysore/what-is-laya-laya-vs-jev-with-live-demo-4j6e)

**Soft accuracy.** On typed-decisions Jev scores 0.580 vs Laya 0.471, even though Laya's argmax accuracy is higher (0.766 vs 0.727). [huggingface](https://huggingface.co/convaiinnovations/laya) Jev's distributions match the teacher better. The exact soft-accuracy formula, 1 − E|level − mode|/(L − 1), was **not verified** in the Laya source.

**Not verified.** No primary source was found for any of these:
- Laya issue #776 ("reproduction to within 0.0003")
- the Bryo AI email-vs-Gemini test
- the Classmethod routing test
- Bartosz Mikulski's tests

Treat them as unconfirmed.

### 2.3 Other independent head-to-heads
- harrymunro: Jev 92.9% vs Laya 65.3% on 1,470 synthetic items. Jev won all 19 questions. [github](https://github.com/harrymunro/jev-laya-benchmark) [laya](https://laya.tools/laya-benchmarks)
- LiteLLM: Jev matched the expected tier on 95.00% of 240 calls vs Haiku's 73.75%. [litellm](https://docs.litellm.ai/blog/jev-auto-router-benchmark)
- JevBench v1.4.2: Jev ranks #2 (63.29), Laya #41 (30.25). [laya](https://laya.tools/laya-benchmarks)
- Decision Index 0.2.1: Laya ranks 60th (6.0), Lavoir (ModernBERT-large) 54th (8.7). [github](https://github.com/jsboige/CoursIA/issues/18204)
- **Small zero-shot encoders sit at the bottom of every composite board.**

---

## 3. Alternative decision models (2025–2026)

### 3.1 Hosted
| Model | Facts |
|---|---|
| **OpenAI Decisions API** | Model is **GPT-6 Luna** (not "GPT-5.6 Luna"); [Fortune](https://fortune.com/2026/10/08/jev-an-ai-for-making-quick-decisions-has-been-a-viral-hit-in-silicon-valley-but-openai-is-hot-on-its-heels/) Luna itself was released Sep 22. Announced at DevDay Sep 29, public beta Oct 6, 2026. `POST /v1/decisions`, predicate/choice/score, text **and images**. $0.10/1M input, free output, 1,050,000-token context, up to 200 questions per request (OpenRouter). OpenAI claims "about 10x faster" than Luna via the Responses API. Max options not documented [vercel +4](https://vercel.com/i/what-is-openai-decisions-api) |
| Inception Mercury Decide | Free on OpenRouter. Uses the `/v1/systemone` schema (HackerNoon; not independently verified) [hackernoon](https://hackernoon.com/inside-jev-how-decision-models-trade-text-generation-for-typed-calibrated-answers) |

### 3.2 Open decision models (selected)
| Model | Backbone / params | Key reported numbers |
|---|---|---|
| Laya (Convai) | ModernBERT-large + 2-layer head, 421M; mmBERT-base 322M | Typed-decisions 0.766 (fine-tuned), 0.362 zero-shot. T4: 39.5 / 32.8 ms for 1 question; [dev](https://dev.to/vishalmysore/what-is-laya-laya-vs-jev-with-live-demo-4j6e) [besthub](https://www.besthub.dev/articles/open-source-decision-model-laya-vs-jev-speed-wins-zero-shot-fails-befced0a2228) 771 / 337 ms for 50 questions. CPU 193–464 ms [huggingface](https://huggingface.co/convaiinnovations/laya) |
| Phocinae-Largha-150M-v1 | mmBERT-small (384 hidden × 22 layers), 2-layer head with 192-token head context, 144.3M [github](https://github.com/ollaya-dev/ollaya/issues/71) | Typed-decisions 0.797 en / 0.789 zh. Flip rate 3.0%. ECE 0.1313. p50 18.6 ms on RTX 5090; CPU 1-thread ~1.64 s per case (5 decisions). Its JevBench public-231 score is 0.5108. A 0.906 figure in a different PR conflicts [github +2](https://github.com/OmniJev/awesome-jev-gallery/pull/33) |
| Kev family | Qwen3.5/3.8 0.8B–27B + LoRA + pointer head [dev](https://dev.to/ayush7614/kev-an-open-source-jev-alternative-i-ran-locally-gek) [github](https://github.com/jaredpalmer/kev) | Kev-9B 0.822 vs Jev 0.857 (new-source dev set). Decision Index ECE 0.16 (Kev-9B) [github](https://abdelstark.github.io/awesome-typesafe-jev/projects/gh-fstandhartinger-jevbench/) [github](https://github.com/jaredpalmer/kev/blob/main/PLAN.md) |
| JevOne / Xor 1.2 (Juspay) | Qwen3.6-35B-A3B, 65.5 GB bf16 [github](https://github.com/apolinario/decision-index/pull/27) | Xor JEVBench public: 0.907 accuracy, ECE 0.0733. Decision Index score 52.24 [huggingface](https://huggingface.co/juspay/xor) [github](https://github.com/apolinario/decision-index/pull/27) |
| decider-35b-a3b | Qwen3.5-35B-A3B | Best-calibrated Decision Index entry: ECE 3.1 points, mean confidence 0.673 vs accuracy 0.675 [dev](https://dev.to/mapika/decider-one-forward-pass-typed-decisions-calibrated-probabilities-32c9) |
| laya-tiny | 3.14M distilled student, INT8 | 0.63 ms CPU p50, 3.71 MB. INT8 agreement 100% [github](https://github.com/StevenLi-phoenix/laya-tiny) |
| GLiNER2.5 (fastino) | ~0.5B | Banking77 0.610 at 295.5 ms local CPU; AG News 0.700 at 44.9 ms [github](https://github.com/AbdelStark/jev-benchmarks/blob/main/results/reports/btzsc-pilot-v1.md) |

### 3.3 Rerankers relevant as Maya stage-1 / backbone donors
| Model | Params | Arch | Metric |
|---|---|---|---|
| cross-encoder/ettin-reranker-17m-v1 | 17.6M (hidden 256, 7 layers) | Ettin/ModernBERT, CLS → Dense → LN → Dense | MTEB(eng, v2) Retrieval NDCG@10 0.5576; NanoBEIR 0.6746 (fp32); 7,517 pairs/s on H100 with bf16+FA2, no padding [huggingface +3](https://huggingface.co/cross-encoder/ettin-reranker-17m-v1) |
| ettin-reranker-32m-v1 | 32.8M (384, 10 layers) | same | — [huggingface](https://huggingface.co/blog/ettin-reranker) |
| ettin-reranker-68m-v1 | 68.6M (512, 19 layers) | same | — [huggingface](https://huggingface.co/blog/ettin-reranker) |
| ettin-reranker-150m-v1 | 150.9M (768, 22 layers) | same | Strongest under 600M (author's claim) [huggingface](https://huggingface.co/blog/ettin-reranker) [huggingface](https://huggingface.co/blog/ettin-reranker) |

Tom Aarsen's Hugging Face blog "Introducing the Ettin Reranker Family" (19 May 2026) says all six were trained with "pointwise MSE on mixedbread-ai/mxbai-rerank-large-v2 scores over cross-encoder/ettin-reranker-v1-data" (the teacher is 1.54B), that "All six accept up to 8K tokens of context", and that the 17M is "the fastest reranker in the whole comparison, at 7517 pairs per second".

**Not verified.** No figures were retrieved for gte-reranker-modernbert-base, granite-embedding-reranker-english-r2, Qwen3-Reranker-0.6B, bge-reranker-v2-m3 or mxbai-rerank-base-v2. Rerankers are pointwise, so they are not decision models. They have no option-set normalisation and no calibration.

Also **not found**: the hotchpotch/S1MB-leaderboard and mayafree/typed-decision-leaderboard spaces, VictorNanka/nev-0.8b, jaswanthsanjay88/jev-0.5b, go-laya, OpenJevSwift, Snugasabug/laya-finetuned-rlcd and shanaka95/laya-fintiment.

---

## 4. Reverse-engineering blueprint for "Maya" (Ettin 17M–68M, ONNX, CPU, 512 MB)

**Positioning.**
- **Target.** Laya-class or better on ≤20 options, with real calibration.
- **Above 20 options.** Do not promise Jev parity. Reaching the ~0.6 range on Banking77 needs either fine-tuning or a two-stage pipeline.
- **Why parity is out of reach.** Jev's advantage comes mainly from pretrained knowledge (MMLU-Pro 84.6%), which 17–68M encoders lack.

**Backbone compute** (back-of-envelope, non-embedding parameters ≈ 12·L·d²; *estimate, not measured*):
| Backbone | Non-embedding params | vs mmBERT-base |
|---|---|---|
| Ettin-17M | ≈5.5M | ~28× less compute |
| Ettin-68M | ≈60M | ~2.6× less compute |
| mmBERT-base (Laya multilingual) | ≈156M | — |

**CPU latency estimates.** laya-multilingual measured 307 ms for a 261-token state on an i9-14900HX. [laya](https://laya.tools/laya-benchmarks) Scaling from that suggests:
- Ettin-17M: ~5–15 ms per 512-token call with INT8.
- Ettin-68M: ~60–120 ms per 512-token call with INT8.

INT8 weights take ≈18 MB (17M) or ≈70 MB (68M), which fits comfortably in 512 MB.

### Trick 1: Encode the state once; give questions block-isolated branches
- **What.** Pack `[state][q1 + options][q2 + options]…`. State tokens see only the state. Each question block sees the state plus itself, never its siblings. Give each question's position ids a continuation of the state's position ids, so RoPE distances to the state are identical across questions.
- **Evidence.**
  - Jev: secret-in-sibling gives p=0.00. Latency is flat: 136 → 170 ms from 1 to 50 questions (harrymunro) and 86.5 → 81 ms server time (Hume). [archerhume](https://archerhume.com/posts/jevs-architecture-unmasked/) [github](https://github.com/harrymunro/jev-laya-benchmark)
  - Kev: packed vs separate max Δp 3.7e-6. [github](https://github.com/jaredpalmer/kev/releases)
  - Laya's per-question re-encoding is the counter-example: 50 questions take 771 ms on a T4, [huggingface](https://huggingface.co/convaiinnovations/laya) and on an M3 Pro Laya loses to Jev above 3–4 questions per request. [github](https://github.com/harrymunro/jev-laya-benchmark)
- **ModernBERT caveat.** Local layers use a 128-token sliding window (Ettin/ModernBERT; mmBERT documents 128). [github](https://github.com/ollaya-dev/ollaya/issues/71) The window must be computed in position ids, not sequence offsets, or questions far from the state lose local access to it. Per Tom Aarsen's Ettin reranker blog, "ModernBERT uses global attention only every third layer and the other two-thirds use local-window attention… those few global layers carry enough signal", so the global layers carry the cross-block signal.
- **Cost.** Zero parameters. An explicit additive mask in ONNX (L×L, ~1 MB fp32 at L=512) gives up FA2 unpadding. Cost per extra question is roughly linear in that question's own tokens instead of the full state.

### Trick 2: Parallel option layout + small listwise interaction
- **What.** Every option starts at the same position id, right after the instruction, and options cannot attend to each other in the encoder. This makes the logits permutation-equivariant. [github +2](https://github.com/NandhaKishorM/laya/pull/951)
  - Then add a 1-layer, no-positional-encoding attention block over pooled option vectors plus the question vector, set-transformer style.
  - This restores the listwise behaviour Jev shows ("none of the above", the −0.28 log-odds context effect) without bringing back position bias.
- **Evidence.**
  - Laya PR #951, typed-decisions, one seed. Parallel layout: 0.764 accuracy listed and shuffled, 100% same answer under shuffle, max Δp 0.003. Sequential: 0.779 / 0.767 / 91.7% / 0.267. [github](https://github.com/NandhaKishorM/laya/pull/951)
  - Laya's shipped slot logits on identical options are [+1.68, +1.47, +0.11, −1.35, −1.91]. That spread is decided by position alone. [github](https://github.com/NandhaKishorM/laya)
  - nibzard measured 13% permutation flips on Jev, so even Jev has residual order sensitivity. Hume found reversal moved one probability from 0.84–0.89 to 0.93–0.96. [archerhume](https://archerhume.com/posts/jevs-architecture-unmasked/) [github](https://github.com/nibzard/decision-model-benchmark)
- **Caveat.** Switching shipped weights to parallel zero-shot fell from 0.795 to 0.54 on MASSIVE-20. The layout must be trained from the start, not retrofitted. [github](https://github.com/NandhaKishorM/laya/pull/951)
- **Also.** Train with random option shuffling (shuffle_options raised same-answer to 95.0%). [github](https://github.com/NandhaKishorM/laya/pull/951) Use neutral or descriptive labels for noul instead of bare yes/no/true/false: Laya's `false:`/`true:` labels dominate answers, [huggingface](https://huggingface.co/convaiinnovations/laya) and the Loupe project's lint bans them. [github](https://github.com/sambawy01/jevistication/issues/8)
- **Cost.** About +0.3–1M parameters for the set layer at d=256–512. Under 1 ms on CPU.

### Trick 3: Per-option spans with a pointer/bilinear readout (no shared option budget)
- **What.** Give each option its own token span; never divide a fixed `head_max_len` by K. Read out with s_i = h_qᵀ·W·h_optᵢ (+ b), where h_optᵢ is a boundary or reserved marker token, or a mean pool of the option span, then softmax over that question's options. Use reserved, untokenisable boundary tokens so text cannot forge an option.
  - Drop Laya's separate act/escalate head (the brief reports it as dead; not verified here). Derive escalation from the calibrated distribution plus thresholds instead.
- **Evidence.**
  - Laya's 3-tokens-per-label starvation gives 0.425. [medium](https://medium.com/@visrow/what-is-laya-laya-vs-jev-with-live-demo-42c2ab494e02) Raising `head_max_len` to 512 lifts it to 54.3% (#102) or 0.554 (#950). [github](https://github.com/NandhaKishorM/laya/issues/102) [github](https://github.com/NandhaKishorM/laya/pull/950)
  - Jev's own 32k-per-branch budget gives 100% on N=255 code-word lookups. [github](https://github.com/nibzard/decision-model-benchmark) [typesafe](https://docs.typesafe.ai/models)
  - Kev's pointer head works at 0.5B. [huggingface](https://huggingface.co/jaredpalmer/kev-0.5b) Hume's evidence of no spill to neighbouring options at 200 options is consistent with a pointer. [archerhume](https://archerhume.com/posts/jevs-architecture-unmasked/)
- **Cost.** W is d×d: 65K parameters at d=256, 262K at d=512. Sequence length grows with Σ option tokens, so at 77 options × ~6 tokens ≈ 460 tokens, which pushes a 17M model toward ~1k-token sequences.

### Trick 4: Shortlist then listwise rerank above ~20–30 options
- **What.** Stage 1 scores every option independently with a cheap scorer (an Ettin-17M bi-encoder with cached option embeddings, or ettin-reranker-17m), keeping the top k≈16–20. Stage 2 runs the full Maya listwise question on those k. TypeSafe does the same above 255. [typesafe](https://typesafe.ai/blog/introducing-system-one-models-and-jev)
- **Evidence.**
  - Laya #102: shortlist k=20 lifted Banking77 from 54.3% to 60.8%, recall@20 was 97.8%, and CPU p50 fell from 309.0 to 169.9 ms. [github](https://github.com/NandhaKishorM/laya/issues/102)
  - Laya #950: `predict_tournament` went from 0.430 to 0.610 on Banking77 and cut ECE from 0.350 to 0.082. CLINC150 went from 0.625 to 0.876. [github](https://github.com/NandhaKishorM/laya/pull/950)
  - **Warning.** A *weak* built-in embedder shortlist scored 0.224. [github](https://github.com/NandhaKishorM/laya/pull/950) Stage-1 quality is the whole game, so train it on the same label descriptions.
- **Cost.** With cached option embeddings, stage 1 costs one state encode plus a dot product (~5–15 ms on 17M INT8, estimated). Stage 2 is one more Maya call on ~k·6 tokens. Total roughly 1.5–2× a single call; tournament p50 was 145 vs 69 ms in Laya. [github](https://github.com/NandhaKishorM/laya/pull/950)

### Trick 5: Proper-scoring plus soft distillation training, per-bucket temperature, weight-only INT8
- **Train.** Minimise soft cross-entropy against teacher distributions (Jev or Xor/decider outputs, or a strong LLM's normalised option probabilities). Add Brier or spherical terms, plus RPS for score questions. This mirrors Laya's RLCD (log + spherical + RPS reward, Gaussian logit noise, REINFORCE with a group-mean baseline). [huggingface](https://huggingface.co/convaiinnovations/laya) A plain soft-CE distillation gets most of the benefit at lower variance.
  - decider-35b-a3b reached the best Decision Index calibration "with no RL step". [dev](https://dev.to/mapika/decider-one-forward-pass-typed-decisions-calibrated-probabilities-32c9)
  - Add a probability floor or label smoothing (ε≈1e-3) to avoid Jev's exact-zero failure (16% on DAIR Emotion). [github](https://github.com/AbdelStark/jev-benchmarks/blob/main/results/reports/btzsc-pilot-v1.md)
- **Calibrate.** Fit one temperature per (question type × cardinality bucket {2, 3–5, 6–20, 21+}) on held-out data.
  - Laya: raw ECE 0.466 → 0.081 after fitting. [dev](https://dev.to/vishalmysore/what-is-laya-laya-vs-jev-with-live-demo-4j6e)
  - Kev: T=1.47 took ECE 0.065 → 0.031. [github](https://github.com/jaredpalmer/kev/releases)
  - Kev on WANLI: a workload temperature took ECE 0.131 → 0.037. [github](https://github.com/jaredpalmer/kev/blob/main/PLAN.md)
- **Quantise.** Use ONNX `MatMulNBits` weight-only INT8 and keep activations in fp32 (ORT ≥ 1.18). [huggingface](https://huggingface.co/inferenceprince/laya-onnx-int8)
  - inferenceprince/laya-onnx-int8: 100% argmax agreement, vs 76.9% (dynamic per-channel) and 69.2% (dynamic per-tensor). [huggingface](https://huggingface.co/inferenceprince/laya-onnx-int8)
  - Laya issue #790: shipped dynamic per-channel INT8 collapsed to 31/96 (32%) agreement [github](https://github.com/NandhaKishorM/laya) and per-tensor reached 64/96 (67%). On the multilingual checkpoint: 40% vs 83%. [github](https://github.com/NandhaKishorM/laya/issues/790)
  - The cause is ModernBERT's outlier activation channels. [huggingface](https://huggingface.co/inferenceprince/laya-onnx-int8)
- **Cost.** Temperature scaling adds 4–12 scalars and nothing at runtime. Weight-only INT8 gives about 4× smaller weights than fp32. CPU speedup is modest because dequantisation happens in-kernel, but there is no accuracy loss.

---

## Recommendations
1. **Ship-gate metrics** (all measurable before release):

   | Metric | Gate |
   |---|---|
   | Permutation flip rate | ≤ 3% (Phocinae 3.0%, Jev 13%) |
   | ECE per cardinality bucket | ≤ 0.08 |
   | INT8 vs fp32 argmax agreement | ≥ 99% |
   | Exact-zero true-label probability | 0% |

2. **Benchmark on full Banking77-77, CLINC150, typed-decisions and JEVBench public-231.** Quote Jev at 0.76–0.79 on Banking77-77, not 0.87.
3. **Start with Ettin-32M or 68M for the listwise stage and Ettin-17M for stage-1 shortlisting.** 17M alone is unlikely to carry 20+ option semantics zero-shot.
4. **Treat OpenAI's Decisions API as the hosted competitor** on multimodal and price (GPT-6 Luna, $0.10/M, 200 questions, 1.05M context). Maya competes on locality, determinism and permutation invariance.

## Caveats
- Hume's architecture is inference from one account and one region on `jev-1.13.0`. The MoE claim is speculative, [pasqualepillitteri](https://pasqualepillitteri.it/en/news/17263/typesafe-jev-open-source-clones-free-rtx-3090) [archerhume](https://archerhume.com/posts/jevs-architecture-unmasked/) and TypeSafe can change the backend silently.
- Many Laya and Jev comparisons mix tasks, sample sizes (n=100 for AbdelStark rows) and hardware. Laya's model card states its Jev figures are "third-party published, never measured here". [huggingface +2](https://huggingface.co/convaiinnovations/laya)
- Business and adoption figures come from investors or the company, not from measurement:
  - **Funding.** Bloomberg reported on 9 Oct 2026 (via RuntimeWire) that TypeSafe "had raised about $870 million at a $7.5 billion valuation in a financing led by Andreessen Horowitz". a16z's own post that day says "we're leading the investment in TypeSafe".
  - **Adoption.** a16z claims "25% of the fortune 500 enterprises have integrated Jev", while Bloomberg attributes "roughly one-third" to TypeSafe.
  - **Token volume.** The trillion-tokens-per-day figure comes from Almeida's WSJ interview, and a16z's "1 trillion tokens generated in merely 3 days" is a different metric.
  - **Other.** Mercury Decide and the items flagged "not verified/not found" above remain unconfirmed.
- The Maya latency figures in §4 are back-of-envelope estimates, not measurements. Profile on your target CPU with onnxruntime before committing.