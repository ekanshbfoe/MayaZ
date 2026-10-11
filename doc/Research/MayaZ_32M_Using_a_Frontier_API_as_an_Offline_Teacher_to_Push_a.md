# MayaZ-32M: An Offline Frontier-Teacher Strategy for Pushing a 32M Decision Encoder from 78.8% toward 85%

A frontier API used offline as a second teacher can probably take MayaZ from 78.8% to about 82–84% on the internal calib mix. Reaching ≥85% is realistic only on a test split that has few subjective items (GoEmotions, Amazon stars). The biggest gains will not come from "smarter soft labels". They will come from three other uses of the frontier model: (a) finding and removing training items whose gold label is wrong, (b) generating contrastive neighbours that isolate each decision rule, and (c) reshaping the soft-label mass so the student stops being under-confident. Retrain from scratch on the merged corpus (one run costs about 12 T4-minutes), then soup the seeds. Continued training is not needed, because forgetting is avoidable when a full retrain is this cheap.

## TL;DR

- **The diagnosis needs correcting.** Every current training target already makes gold the argmax, so Kev-4B noise cannot directly teach wrong answers. What it does is flatten margins: a 0.5·teacher + 0.5·one-hot target can leave gold at only ~0.55. That fits the 440 under-confident failures. The 538 wrong-argmax failures sit mostly in buckets where the validation gold is itself noisy or ambiguous, and no teacher can fix those. So the frontier teacher's value is in cleaning labels, shaping soft mass and generating contrastive data, not in "higher-order logic" alone.
- **85% is a stretch on the internal mix and plausible on a less subjective test mix.** In the GoEmotions paper (Demszky et al.), the authors' BERT model "achieves an average F1-score of .46 across our proposed taxonomy". On 5-star tasks, Joulin et al. (arXiv 1607.01759, Table 1) report a char-CNN at 62.0% on Yelp Review Full and 59.5% on Amazon Review Full, and the best deep model (29-layer VDCNN) reaches 64.26% on Yelp Full, because adjacent stars blur together. If ~20% of the evaluation mix is subjective with a ~62% ceiling, every other bucket must average ~91% to hit 85% overall. That is achievable for banking77/clinc/dbpedia, but hard for boolq/snli at 32M parameters.
- **Recommended plan, about $80–$250 of batch API spend plus ~15 T4-hours:**
  - Use out-of-fold student predictions and cleanlab to select ~8k training items. Relabel them with a cheap model, then escalate the ~3k contested ones to a frontier model sampled k=3.
  - Generate ~6 label-flipping minimal pairs for each of ~1,500 failure-analogue seeds, and verify each pair with a different model family.
  - Arbitrate targets with explicit rules: drop indefensible gold, keep gold argmax with a real margin, and use deliberately soft targets for ambiguous items. Use SORD for star ratings.
  - Retrain from scratch, greedy-soup the seeds, and gate every candidate on per-bucket calib metrics.
  - Never generate from the test split, or from the calib half you report on.

## Key Findings

| # | Finding | Basis |
|---|---|---|
| 1 | Rationale distillation's headline gains (a 770M T5 beating 540B PaLM; +8% over standard fine-tuning and +13% over distillation on ANLI) depend on a *generative* multi-task student. [researchgate](https://www.researchgate.net/publication/372916020_Distilling_Step-by-Step_Outperforming_Larger_Language_Models_with_Less_Training_Data_and_Smaller_Model_Sizes) [aclanthology](https://aclanthology.org/2023.findings-acl.507.pdf) MayaZ cannot generate, so it can only use rationales indirectly. | Evidence (Hsieh et al., ACL Findings 2023) |
| 2 | Mixing hard and soft labels consistently beats pure soft-label distillation, and confidence- or entropy-guided mixing works best. [arxiv](https://arxiv.org/html/2605.26246v1) | Evidence (Bridge–Garden, arXiv 2605.26246) |
| 3 | With few annotations per item, training on gold plus soft labels beats either alone on hard (accuracy) metrics. [acm](https://dl.acm.org/doi/10.1613/jair.1.12752) [uu](https://research-portal.uu.nl/en/publications/learning-from-disagreement-a-survey/) | Evidence (Uma et al., JAIR 2021) |
| 4 | Benchmark gold labels contain errors. Northcutt, Athalye & Mueller "estimate an average of at least 3.3% errors across the 10 datasets", and "51% of the algorithmically-flagged candidates are indeed erroneously labeled, on average"; Amazon Reviews has ~390k estimated errors (~3.9%). In a human check of 1,000 CL-flagged Amazon items, 732 were confirmed as errors. | Evidence (Northcutt et al., NeurIPS D&B 2021) |
| 5 | Even GPT-4 cannot relabel every noisy sample correctly. LLM-generated label noise is context-dependent. SiDyP (Ye, Shah, Zhang & Chava, Georgia Tech; KDD '25) raises a BERT classifier fine-tuned on zero-shot and few-shot LLM-labelled data "by an average of 7.21% and 7.30% respectively". | Evidence (NoiseAL, ACL 2024; SiDyP, arXiv 2505.19675) |
| 6 | LLM-generated counterfactuals improve OOD robustness and calibration of small models. They still underperform human-written counterfactuals on hard, human-written test sets. [arxiv +2](https://arxiv.org/pdf/2503.04463) | Evidence (EACL 2024; arXiv 2503.04463; EMNLP Findings 2023) |
| 7 | Frontier LLM distributions are spiky: models suppress all but one label, and larger models show lower entropy. Raw LLM probabilities need calibration before they are used as soft targets. [arxiv](https://arxiv.org/pdf/2505.17510) [arxiv](https://arxiv.org/html/2505.17510) | Evidence (arXiv 2505.17510) |
| 8 | Weight-space averaging comes with "no additional inference or memory costs" (Wortsman et al., Model Soups, ICML 2022), and a ViT-G soup "attains 90.94% top-1 accuracy on ImageNet". On text, greedy soups add up to +0.7 on BERT-base GLUE tasks, and WiSE-FT adds +0.8 to 3.3 pp on transfer datasets. | Evidence (Wortsman et al., ICML 2022) |
| 9 | Training is so cheap (706 s per 3-epoch run) that retraining from scratch with many seeds dominates continued fine-tuning on risk. | Judgement |

---

## 1. Research survey: transferring decision quality into a 32M encoder

### 1.1 The student

MayaZ is built on jhu-clsp/ettin-encoder-32m. That model comes from the Ettin suite of paired encoder-only and decoder-only models (17M–1B parameters, trained on up to 2T tokens with an open ModernBERT-style recipe). [arxiv](https://arxiv.org/abs/2507.11412) [huggingface](https://huggingface.co/jhu-clsp/ettin-encoder-68m) The Ettin paper reports that its encoders beat ModernBERT and that "the tested encoders are stronger on classification and retrieval" than matched decoders. [arxiv](https://arxiv.org/abs/2507.11412) [arxiv](https://arxiv.org/pdf/2609.01657) The paper's results table shows a large jump from Ettin-Enc-32m (83.4 on one aggregate column) to Ettin-Enc-400m (91.3). [arxiv](https://arxiv.org/pdf/2507.11412) I could not confirm which benchmark that column is, so treat this as unverified. **Implication (judgement):** a fine-tuned ettin-encoder-400m is a cheap, permitted *offline* third teacher. It runs on Kaggle, needs no API and adds nothing at inference.

### 1.2 Method-by-method applicability to a non-generative, probability-output student

| Method family | Key evidence (2023–2026) | Applies to MayaZ? | How to adapt |
|---|---|---|---|
| **Distilling Step-by-Step** (Hsieh et al. 2023) and successors (QCRD, arXiv 2405.13014, which uses temperature-sampled diverse rationales plus contrastive quality filtering) [arxiv](https://arxiv.org/pdf/2405.13014) | The model trains on labels plus rationales as multi-task (L = L_label + λL_rationale). A 770M T5 beat few-shot 540B PaLM using 80% of the data, and multi-task training beat concatenating rationale and label into one target. [alphaxiv +2](https://www.alphaxiv.org/abs/2305.02301) | **Not directly.** The gain comes from a decoder that learns to generate rationales. | Use rationales to (i) improve the *teacher's* label quality (rationale-before-probabilities), (ii) derive evidence spans for a training-only token-tagging auxiliary head, and (iii) seed contrastive minimal pairs. Judgement: (iii) is the most reliable route for an encoder. |
| **Rationale or explanation as an auxiliary target** | No 2024–2026 encoder-specific result was verified in this research. | Partially | Add a training-only span head (BIO over input tokens) supervised by teacher-quoted evidence spans, and discard it at export so the parameter count is unchanged. Unverified for this setting; ablate it. |
| **Multi-teacher KD and teacher weighting** | CA-MKD (ICASSP 2022) weights each teacher per sample by agreement with ground truth, so predictions closer to one-hot labels get larger weights. GOVERN (EMNLP Industry 2024) weights by gradient orientation. MT-BKD (arXiv 2605.27967) uses entropy-based per-sample weights. [arxiv +2](https://arxiv.org/html/2605.27967v1) | **Yes, directly** | Weight Kev-4B against the frontier teacher per item by (a) agreement with defensible gold and (b) inverse entropy across k samples. See the §2.4 rules. |
| **Hard/soft mixing** | Bridge–Garden (arXiv 2605.26246) finds that "mixing hard and soft labels consistently yields better results" and proposes confidence-, entropy-, curriculum- and risk-guided mixing. [arxiv](https://arxiv.org/html/2605.26246v1) | **Yes** | Use an entropy-adaptive α in α·one-hot + (1−α)·soft, instead of a flat 0.5. |
| **Noisy-label handling** | Confident learning estimates the joint of noisy and true labels from out-of-sample probabilities. In Northcutt et al., 51% of algorithmically flagged candidates were real errors on average. NoiseAL (ACL 2024) has an LLM active annotator rectify the flagged subset and notes that "even the powerful GPT-4, cannot generate right labels for every sample". SiDyP (arXiv 2505.19675) raises BERT by 7.21%/7.30% on zero-/few-shot LLM-labelled data. Active Label Correction (EMNLP 2024) auto-corrects only very high-confidence contradictions. [arxiv +4](https://arxiv.org/pdf/2103.14749) Noise correction on subjective data (arXiv 2311.00619) lifts GoEmotions F1 from 47.95 to 50.3 with multitask plus label correction. [arxiv](https://arxiv.org/pdf/2311.00619) | **Yes; this is the highest-value lever** | Get 5-fold out-of-fold student probabilities, run cleanlab, send flagged items to the frontier model, then prune (do not flip) indefensible gold. |
| **Learning from disagreement** | Uma et al. (JAIR 2021): soft labels beat gold only "with substantial datasets, providing many judgments by high-quality coders". Otherwise, "leveraging both gold and soft labels generally achieved the best results in the hard evaluation." [acm](https://dl.acm.org/doi/10.1613/jair.1.12752) [uu](https://research-portal.uu.nl/en/publications/learning-from-disagreement-a-survey/) Fornaciari et al. (NAACL 2021) use the annotator distribution as an auxiliary task. [aclanthology](https://aclanthology.org/2021.naacl-main.204/) Crowd-Calibrator (arXiv 2408.14141) uses disagreement-derived soft labels for calibration and abstention. [arxiv](https://arxiv.org/pdf/2408.14141) | **Yes, for GoEmotions, Amazon and prompt-injection** | Keep gold as the main target and add the frontier distribution as a *separate* auxiliary KL term. Do not blend everything into one target. |
| **LLM probability elicitation** | Post-2025 flagship models: a verbalized-confidence recipe cut AECE from 8.9% to 3.8% (arXiv 2609.10996). [arxiv](https://arxiv.org/html/2609.10996v1) Counter-evidence: LLMs "capture emotion labels, not emotion uncertainty" (arXiv 2604.27345), and suppress all but one label in multi-label tasks (arXiv 2505.17510). [arxiv](https://arxiv.org/html/2505.17510) | **Yes, with calibration** | Use k-sample averaging plus temperature fitting against gold on calib-dev (§2.3). |
| **Counterfactual and contrastive synthesis** | EACL 2024: LLM counterfactual augmentation "consistently enhances OOD performance and improves model calibration". Active generative CDA (EMNLP Findings 2023): 18–20% robustness gain and 14–21% error reduction using 10% human-annotated counterfactuals. Classifier-guided LLM counterfactuals (arXiv 2503.04463) beat unguided ones but trail human-written counterfactuals on challenging human test sets. SALAD (arXiv 2504.12185) contrasts LLM-generated label-flipping negatives. [arxiv +3](https://arxiv.org/pdf/2503.04463) | **Yes; second-highest lever** | Generate minimal pairs from training seeds that resemble failures, then verify each with a second model family. |
| **Curriculum and hard-example mining** | Supported indirectly: M-RARU active KD (arXiv 2511.11574) selects informative samples for LLM labelling to cut API cost. [arxiv](https://arxiv.org/html/2511.11574v1) | Yes (selection) | Use out-of-fold entropy/margin and cluster coverage (§2.6). |
| **Self-training on unlabelled public text** | Judgement only; no 2024–2026 source for this setting was verified here. | Optional | It adds domain coverage, but every item the frontier model labels costs money. Lower priority than relabelling. |
| **Ordinal targets** | SORD (Díaz & Marathe, CVPR 2019) encodes metric penalties into soft labels and gains about 2% over the baseline. CORN (arXiv 2111.08851) provides rank-consistent ordinal networks. D3O (arXiv 2607.23575) notes that SORD's fixed soft labels can raise MAE compared with adaptive distributions. [arxiv +3](https://arxiv.org/pdf/2111.08851) | **Yes for the score primitive** | Mix SORD around gold with the frontier ordinal distribution. CORN would require a head change, so skip it to keep the head locked. |
| **Yes/no (noul) as NLI** | ChaosNLI (Nie et al., EMNLP 2020): see §3.6. | Yes | Phrase generated noul items as premise and hypothesis pairs. |
| **Frontier-to-small-classifier distillation** | GLiClass (arXiv 2508.07662) trains GLiNER-style joint text–label encoders on synthetic LLM data, runs ~10× faster than cross-encoders, and ships a logic/NLI synthetic set. [knowledgator](https://docs.knowledgator.com/docs/frameworks/gliclass/intro/) [huggingface](https://huggingface.co/papers/2508.07662) A "correctness-gated multi-teacher distillation" audit (arXiv 2609.09702) reports decision shifts and lost label functionality. I saw only its title and references, so its content is unverified. | Yes (design pattern) | Gate frontier labels on correctness or defensibility before distilling. |

---

## 2. Active-learning and relabelling plan

### 2.0 A leakage problem to fix first

The 583 failing edge cases come from the **calib split**. If you relabel them, or generate neighbours from them, and then train on the result, the calib split stops being an honest early-stopping and selection set. **Decision:**

1. Split calib (2,538 items) by group into **calib-dev** (~1,270) and **calib-holdout** (~1,270). Report only on calib-holdout and the official test.
2. Use the calib-dev failures only to build a **failure taxonomy**. The frontier model summarises error *types*, for example "4-star vs 5-star with hedged praise" or "clinc OOS vs a near intent". Never copy their text.
3. Find the *training-side* analogues of those failure types with out-of-fold student predictions over the 44,562 training items. Those analogues become your relabelling and generation seeds.
4. Never send test items to any API. Dedupe all generated text against test and calib-holdout (§2.5).

### 2.1 Pipeline overview

```
Step 1  5-fold OOF: train 5 students on 4/5 of train each (~1 GPU-h total) → out-of-sample p_student for all 44,562
Step 2  cleanlab find_label_issues(p_oof, gold) + entropy/margin + Kev-4B disagreement → candidate pool
Step 3  Cheap-tier relabel (1 sample, batch API) on ~8k selected items
Step 4  Escalate contested items (~3k) to frontier tier, k=3 samples at T≈1
Step 5  Calibrate frontier distributions (fit temperature per primitive on calib-dev gold)
Step 6  Arbitrate → final targets + keep/prune/weight decisions
Step 7  Generate minimal pairs from ~1,500 failure-analogue seeds (≈6 each); verify with a different model family
Step 8  Dedupe vs test + calib-holdout; retrain; evaluate per bucket
```

### 2.2 Prompt templates

**Template A: relabel and judge (choice or noul)**

```text
SYSTEM (cached prefix):
You are an expert annotator auditing a labelled dataset for a decision classifier.
You will see one item: an input text, a question, and a closed list of options.
Think privately, then output ONLY valid JSON matching the schema. Do not add options.
Rules:
- Probabilities must cover every option exactly once and sum to 1.0.
- Express genuine uncertainty: if two options are both reasonable readings, split mass between them.
- "gold_defensible" asks whether a careful annotator following the dataset's labelling
  conventions could reasonably choose the provided gold label — NOT whether it is your top choice.
- Quote evidence spans verbatim from the input (≤3 spans, each ≤12 words).

Schema:
{"probs": {"<option_id>": float, ...},
 "top": "<option_id>",
 "rationale": "<≤40 words: the decision rule that separates top from runner-up>",
 "decision_rule": "<one generalisable sentence, no item-specific words>",
 "evidence_spans": ["...", "..."],
 "ambiguity": "none|mild|genuine",
 "difficulty": 1-5,
 "gold_defensible": "yes|borderline|no",
 "gold_issue": "none|wrong_label|multi_label|ambiguous_input|convention_specific"}

USER:
DATASET: {dataset_name}  PRIMITIVE: {choice|noul}
LABELLING CONVENTION: {1–3 line description of the source dataset's guideline}
QUESTION: {question}
OPTIONS: {id1: text1} | {id2: text2} | ...
INPUT: <<<{text}>>>
GOLD: {gold_id}
```

**Template B: ordinal score (Amazon stars)**

```text
...same SYSTEM, plus:
This is an ORDINAL rating. Adjacent ratings are close; distant ones are far.
Return a unimodal distribution over 1..5 unless the text genuinely mixes strong praise and strong complaint.
Report "expected_rating" (float) and "rating_spread" (std dev).
Consider: explicit star words, intensity of praise/complaint, presence of caveats, return/refund intent.
Schema additions: {"expected_rating": float, "rating_spread": float}
```

**Template C: multi-label-aware emotion (GoEmotions)**

```text
...same SYSTEM, plus:
GoEmotions items may legitimately carry SEVERAL emotions; the classifier must pick one.
Step 1: list every emotion a reasonable annotator might tag, with independent plausibility 0–1 ("plausible").
Step 2: produce "probs" = your distribution over which SINGLE label the dataset's annotators most likely chose.
Schema additions: {"plausible": {"<label>": float, ...}}
```

**Template D: minimal-pair and counterfactual generation (training seeds only)**

```text
SYSTEM:
You create minimal contrastive edits that teach a small classifier a decision rule.
Given a TRAINING item, its verified label, and the decision rule separating it from a confusable label,
write N variants:
 - {n_flip} LABEL-FLIP edits: change as few words as possible so the correct label becomes {target_label};
 - {n_keep} LABEL-PRESERVING paraphrases that keep the label but change surface form (length, register, word order);
 - {n_hard} HARD NEGATIVES: same topic/lexical overlap, different correct label.
Constraints: same domain and style; no named entities from the seed; vary length ±40%;
do not reuse any 5-gram from the seed except domain terms; each variant self-contained.
Output JSON list: [{"text":..., "intended_label":..., "edit_type":"flip|keep|hard", "edit_summary":"≤12 words"}]
USER: SEED: <<<{text}>>> LABEL: {label} CONFUSABLE: {confusable} RULE: {decision_rule} OPTIONS: {...}
```

Generated items are then labelled **blind** with Template A or B by a *different* model family, with the gold field omitted. An item is kept only if the blind label equals intended_label with p ≥ 0.6. This filter follows the practice of checking generated labels with a separate classifier and discarding low-confidence ones (relation-based CDA, arXiv 2410.20710). [arxiv](https://arxiv.org/html/2410.20710v1)

### 2.3 Getting calibrated distributions out of an LLM

1. **Use k=3 samples at T≈1 for contested items and average the probs vectors.** Disagreement across samples is your epistemic signal: if any two samples disagree on top, mark the item ambiguous. Use one sample for routine items.
2. **Use logprob scoring where the API exposes it.** Score each option letter under a single-token answer prompt, and average with the verbalized distribution. Logprob availability varies by provider and model and is unverified for current flagship models, so check before relying on it.
3. **Fit a per-primitive temperature.** On calib-dev, fit T to minimise NLL of the averaged frontier distribution against gold, then apply p^(1/T) renormalised. This corrects the spiky, single-label-suppressing behaviour documented in arXiv 2505.17510. [arxiv](https://arxiv.org/html/2505.17510)
4. **Use ordinal prompts.** Template B forces a unimodal distribution, and you can mix it with SORD: q_sord(k) ∝ exp(−φ·|k−gold|²).
5. **Use multi-label prompts.** Template C separates "plausible" from "chosen". Do not ask an LLM for a single distribution over 28 emotions without this split.

### 2.4 Arbitration rules (gold G, Kev-4B p_K, calibrated frontier p_F)

The metric is **gold accuracy on a test split labelled with the same conventions**. So the rules optimise for agreement with *conventions*, not abstract truth. Flipping training labels toward the frontier's view of "truth" can *lower* test accuracy wherever the gold disagreement is systematic rather than random. This is a judgement call, and it is why the default is *prune*, not *flip*.

| Case | Condition | Target | Weight |
|---|---|---|---|
| R1 Consensus | argmax p_F = argmax p_K = G | 0.8·onehot(G) + 0.2·(½p_F + ½p_K) | 1.0 |
| R2 Frontier backs gold | argmax p_F = G ≠ argmax p_K | α·onehot(G) + (1−α)·p_F, with α = 0.6 + 0.3·(1−H(p_F)/log C). Drop p_K. | 1.0 |
| R3 Genuine ambiguity | ambiguity = genuine or k-samples disagree, and gold_defensible ∈ {yes, borderline} | max(p_F-derived soft, with G forced to be argmax with margin ≥ 0.15); for score items, mix with SORD(G) | 0.7 |
| R4 Probable label error | gold_defensible = no in all k samples, mean max p_F ≥ 0.8, p_K agrees with p_F, *and* cleanlab flagged it | **Prune** from the main loss. Optionally keep as auxiliary KL-only toward p_F at weight 0.2 | 0 (main) |
| R5 Teacher conflict | p_F and p_K disagree with each other *and* with G, and gold is defensible | onehot-heavy: 0.7·onehot(G) + 0.3·p_F | 0.5 |
| R6 Datasets with dbpedia-like 0% disputes | — | Unchanged | 1.0 |

The margin floor in R3 directly targets the 440 under-confident failures. Today a teacher that puts 0.9 on a wrong option yields a 0.55 vs 0.45 target. Under these rules the gold margin never drops below 0.15, except where you have deliberately decided the item is ambiguous.

### 2.5 Neighbour counts, diversity and leakage controls

- **Per seed:** use 6 neighbours (2 flip, 2 keep, 2 hard negatives) by default. Use 10 for the top-50 most-confused label pairs, and 3 for easy buckets. Run an ablation on n ∈ {3, 6, 10} (§3.7). No 2024–2026 source fixes the optimal number for small encoders, so this is a judgement call.
- **Diversity:**
  - Use the 5-gram ban and ±40% length jitter in Template D.
  - Rotate 3 prompt "personas" (customer, terse, verbose).
  - Reject near-duplicates within the generated pool at cosine > 0.92 using an off-the-shelf sentence embedder.
  - Cap generated data at ≤25% of any single (dataset × label) cell.
- **Leakage:**
  - Generate only from training items.
  - Reject any generated item whose max 8-gram Jaccard with any test or calib-holdout item exceeds 0.3, or whose embedding cosine exceeds 0.85.
  - Log the rejection rate per bucket. If it is above 5%, the generator is copying a template, so stop and fix the prompt.

### 2.6 Choosing which of the 44,562 training items to relabel

Priority score = rank-average of the following signals:

1. **cleanlab label-issue score** on out-of-fold probabilities. Out-of-sample probabilities are required: Northcutt et al. compute them via cross-validation when no held-out set exists. [arxiv](https://arxiv.org/pdf/2103.14749)
2. **Out-of-fold student margin** (p1 − p2) below 0.2, or entropy in the top decile.
3. **Kev-4B vs gold disagreement with low Kev-4B confidence.** Disputed items make up 22.6% of the data, about 10k items.
4. **Failure-type match** to the calib-dev taxonomy, via embedding kNN to the taxonomy exemplars.
5. **Cluster coverage.** k-means (k ≈ 300) over embeddings, taking at least 5 items from every cluster in the subjective buckets, so selection is not only boundary-hugging (the cost-aware selection logic of M-RARU, arXiv 2511.11574). [arxiv](https://arxiv.org/html/2511.11574v1)

Suggested quota is ~8,000 items, weighted toward go_emotions, prompt_injections, amazon_reviews, massive and clinc, in proportion to disagreement × bucket size.

### 2.7 Cost estimates

The figures below are list prices from third-party aggregators as of September–October 2026. All three providers offer a **50% batch discount**, and cache reads cost ~10% of input on Claude. [pecollective +2](https://pecollective.com/tools/claude-pricing-guide/) Verify on the official pricing pages before you commit any spend.

Assumptions per labelling call: ~600 input tokens (a ~400-token shared, cacheable system prefix plus the item) and ~250 output tokens. Hidden reasoning or "thinking" tokens are billed as output and can multiply output cost by 2–5×. [spendlint](https://spendlint.dev/pricing/openai-api) Turn reasoning off or set it low for labelling.

| Model (batch price, $/M in / out) | $ per 1k labelling calls (1 sample) | $ per 1k seeds of generation (~700 in / ~720 out) |
|---|---|---|
| Claude Haiku 4.5 ($0.50 / $2.50) [pecollective](https://pecollective.com/tools/anthropic-api-pricing/) | ~$0.93 | ~$2.15 |
| Claude Sonnet 4.6 ($1.50 / $7.50) [evolink](https://evolink.ai/blog/claude-api-pricing-guide-2026) | ~$2.78 | ~$6.45 |
| Claude Sonnet 5.5 ($1.00 / $5.00) [sentra](https://www.sentra.app/articles/claude-api-pricing) | ~$1.85 | ~$4.30 |
| Claude Opus 5.5 ($2.00 / $10.00) [growthcab](https://www.growthcab.com/claude-opus-api-pricing) | ~$3.70 | ~$8.60 |
| GPT-5.4 mini ($0.375 / $2.25) [tokenmix](https://tokenmix.ai/blog/openai-batch-api-pricing) | ~$0.79 | ~$1.88 |
| GPT-5.4 ($1.25 / $7.50) [tokenmix](https://tokenmix.ai/blog/openai-batch-api-pricing) | ~$2.63 | ~$6.28 |
| GPT-5.5 ($2.50 / $15.00) [metacto](https://www.metacto.com/blogs/unlocking-the-true-cost-of-openai-api-a-deep-dive-into-usage-integration-and-maintenance) | ~$5.25 | ~$12.55 |
| Gemini 3.8 Flash ($0.375 / $1.875, introductory through Dec 31 2026) [google](https://cloud.google.com/gemini-enterprise-agent-platform/generative-ai/pricing) [cabina](https://cabina.ai/blog/gemini-api-pricing/) | ~$0.69 | ~$1.61 |
| Gemini 3.1 Pro ($1.00 / $6.00, ≤200K context) [puter](https://developer.puter.com/tutorials/gemini-api-pricing/) | ~$2.10 | ~$5.02 |

**Recommended budget (about $83 before reasoning-token inflation; cap at $250):**

| Stage | Items × samples | Tier | Est. cost |
|---|---|---|---|
| Cheap relabel | 8,000 × 1 | Gemini Flash or GPT-5.4 mini | ~$6 |
| Escalation of contested items | 3,000 × 3 | Sonnet-class | ~$25 |
| Calib-dev failure taxonomy | ~1,270 × 3 | Opus 5.5 or GPT-5.5 | ~$14–20 |
| Minimal-pair generation | 1,500 seeds (~9,000 items) | Sonnet-class | ~$10 |
| Blind verification of generated items | 9,000 × 2 | cheap tier, *different family* | ~$13 |
| Escalation of generated items | 1,800 × 3 | Sonnet-class | ~$15 |

**Ways to cut cost further:**
- Keep the system prompt byte-identical so it caches.
- Batch everything.
- Send the 2,485 test items nowhere.
- Escalate only on disagreement.
- Cap output at ~300 tokens.
- Drop the rationale field for the cheap pass.

---

## 3. Training strategy without catastrophic forgetting

### 3.1 Retrain from scratch or continue from the checkpoint?

| Option | Pros | Cons | Verdict |
|---|---|---|---|
| **Retrain from ettin-encoder-32m on the merged corpus** | No forgetting by construction; targets are consistent; seeds make variance measurable; a ~53k-item corpus × 3 epochs ≈ 14 T4-minutes | Recomputes what v1 already learned (trivial at this cost) | **Primary** |
| Continue from the v1 checkpoint | Fastest route to absorbing the new data | Needs replay, an anchor and a lower LR; the old 0.5/0.5 targets conflict with the new arbitration | Ablation only |

Judgement: forgetting matters when retraining is expensive. Here a run costs ~12 minutes, so the safest way to "preserve 78.8%" is to never depend on a fragile continuation. Instead, require every candidate to beat v1 per bucket on calib-holdout.

### 3.2 If you continue training (ablation recipe)

- **Replay:** 50–70% original data, 30–50% new or relabelled data in each batch. A 25% replay ratio is described as "the upper range suggested by recent work on LLM continual post-training." In one multimodal 7B study, it moved the forgetting measure from −4.4 to −2.8. [arxiv](https://arxiv.org/html/2507.05386v6) That table was not fully verified and comes from a generative LLM, not an encoder. Encoders with cheap data can afford more replay.
- **Learning rate:** peak ≤ 1/3 of the original, short warmup, cosine decay to 0. Use LLRD with ξ = 0.95: Sun et al. (2019) found ξ = 0.95 with lr 2e-5 best for BERT, and warned that low LRs (~2e-5) are needed to avoid catastrophic forgetting. Note that the measured gain was small, 5.42% → 5.40% IMDb error. [arxiv](https://arxiv.org/pdf/1905.05583v3)
- **Anchors:**
  - **KL-to-v1** on replay batches: λ·KL(p_v1 ‖ p_θ), λ ≈ 0.5. SDFT (ACL 2024) is a generative analogue: vanilla fine-tuning dropped HumanEval pass@1 from 13.4 to 9.8, while self-distillation raised it to 15.2. [arxiv](https://arxiv.org/html/2402.13669v1)
  - **L2-SP** toward the v1 weights, α ≈ 1e-3 to 1e-2. In the original vision results, source-task forgetting shrank from −24.1 to −5.3 points on MIT Indoors while target accuracy rose from 79.6 to 84.2, at <1% extra FLOPs. [arxiv](https://arxiv.org/pdf/1802.01483v2)
  - EWC is not worth the Fisher-estimation complexity here, because the "old task" and new task are the same task. Judgement.
- **Weight averaging:** WiSE-FT-style interpolation θ = (1−α)·θ_v1 + α·θ_new, sweeping α ∈ {0.3, 0.5, 0.7} on calib-dev. WiSE-FT's in-distribution gains on transfer datasets were 0.8–3.3 pp in vision. [github](https://github.com/mlfoundations/wise-ft) Its text applicability is unverified.

### 3.3 Weight averaging is the recommended free win

Train 5–8 seeds or hyperparameter variants of the from-scratch recipe and build a **greedy soup** on calib-dev. Add models in order of accuracy and keep each only if calib-dev accuracy improves. The result is still a single 32M model at inference. [arxiv](https://arxiv.org/pdf/2203.05482v3)
- **Evidence:** on BERT-base, greedy soups gave +0.7 on RTE and +0.5 on SST-2. The gains were smaller than in vision. [arxiv](https://arxiv.org/pdf/2203.05482v3)
- **Low-decay EMA (0.999) weights** soup better than high-decay EMA weights. [arxiv](https://arxiv.org/pdf/2203.05482v3)
- **Caveat:** "model soups do not have the same effect" on calibration that ensembles have, [arxiv](https://arxiv.org/pdf/2203.05482v3) so keep the post-hoc temperature scaling.

### 3.4 Loss design

```
L = w_i · [ λ_g · CE(onehot_or_SORD(G), p)            # gold anchor
          + λ_t · KL(q_arbitrated ‖ p) ]               # arbitrated soft target (§2.4)
    + λ_aux · KL(p_F_calibrated ‖ p)  [subjective buckets only]   # disagreement-as-auxiliary
    + λ_span · BCE(span_head, evidence_spans)  [training-only head; ablation]
Start: λ_g = 0.5, λ_t = 0.5, λ_aux = 0.2, λ_span = 0.1 ; generated items: w_i = 0.5 for epoch 1, 1.0 after
```

Pure KD temperature is not needed, because targets are already distributions. Do apply calibrated temperature to p_F *before* arbitration (§2.3).

### 3.5 Curriculum, epochs and early stopping

- **Curriculum (judgement):**
  - Epoch 1: original data plus R1/R2 relabels.
  - From epoch 2: add R3 ambiguous items and generated minimal pairs.
  - Final 10% of steps: uniform sampling, so the last updates do not over-represent hard items.
- **Epochs:** v1's curve flattens over the last ~35k samples, but that is under the old targets. Test 3, 5 and 8 epochs. With cleaner targets the plateau may move.
- **Early stopping:** select checkpoints on calib-dev **macro-over-buckets** accuracy, not micro accuracy. Veto any checkpoint where a non-subjective bucket (banking77, clinc, dbpedia, jailbreak, boolq, snli) drops more than 1.0 pp versus v1, or more than its 95% Wilson half-width if that is larger.

### 3.6 A realistic forecast: is 85% plausible?

**Evidence on ceilings:**
- **GoEmotions:** the BERT baseline reaches .46 macro-F1 (.64 on Ekman groups, .69 on sentiment groups). [aclanthology](https://aclanthology.org/2020.acl-main.372.pdf) Fine-tuned BERTs and augmentation lift this only to ~0.49–0.52. [arxiv](https://arxiv.org/html/2403.06108v2) [arxiv](https://arxiv.org/html/2601.18162v1) Raters (at least 3 per item) are filtered so that labels picked by a single annotator are dropped. [aclanthology](https://aclanthology.org/2020.acl-main.372.pdf) [arxiv](https://arxiv.org/pdf/2109.01900) Zero-shot GPT-4 scored only 34.91% accuracy on 1,000 GoEmotions items; that figure comes from a secondary summary. [emergentmind](https://www.emergentmind.com/topics/goemotions) **Implication:** the frontier teacher is *not* an oracle here.
- **Amazon and Yelp 5-star:**
  - Joulin et al. (arXiv 1607.01759, Table 1) report a char-CNN at 62.0% on Yelp Review Full and 59.5% on Amazon Review Full, and the 29-layer VDCNN reaches 64.26% on Yelp Full.
  - One analysis reports Amazon macro-F1 0.71 vs Yelp 0.55, with >40% of 4-star reviews predicted as 5-star. [arxiv](https://arxiv.org/pdf/2003.10621)
  - MARC recommends MAE over accuracy because labels are ordinal. [arxiv](https://arxiv.org/pdf/2010.02573)
  - Amazon Reviews carries ~3.9% estimated label errors. [arxiv](https://arxiv.org/pdf/2103.14749)
- **NLI (ChaosNLI):**
  - Old SNLI majority labels changed under 100-annotator voting for 3.78% of the full dev set (5.08% for MNLI). [arxiv](https://arxiv.org/pdf/2010.03532v2)
  - On the low-agreement subset, estimated human accuracy is 0.775 against the old labels vs 0.94 against the new majority. [arxiv](https://arxiv.org/pdf/2010.03532v2)
  - Nie, Zhou & Bansal (EMNLP 2020) collected "100 annotations per example for 3,113 examples in SNLI and MNLI". Models "achieve near-perfect accuracy on the subset of data with a high level of human agreement, whereas they can barely beat a random guess on the data with low levels of human agreement", and accuracy "downgrades dramatically (from 0.9 to 0.5)" as agreement falls.
  - Single annotators score ~92% on unanimous control items. [arxiv](https://arxiv.org/pdf/2010.03532v2)
- **Intent:** BERT-base reaches 93.66% on banking77. Contrastive variants reach ~93.9% on banking77 and ~96.5–97.2% on CLINC150. A frozen 22.7M MiniLM with a linear head reaches 92.76%, and BERT-Tiny full fine-tuning reaches 85.16%. [acm +2](https://dl.acm.org/doi/fullHtml/10.1145/3677052.3698608) So a 32M full fine-tune should sit around 90–93% on banking77.

**Bucket model (judgement; replace w_d with your actual calib composition):**

| Bucket | Plausible ceiling for a 32M model on noisy gold | Expected after plan |
|---|---|---|
| dbpedia, jailbreak | 97–99% | +0–1 pp |
| banking77, clinc, massive | 90–96% | +1–3 pp (failure-type minimal pairs) |
| snli, boolq, aegis, cfpb | 80–90% (boolq is the hardest at 32M) | +1–3 pp |
| prompt_injections | 80–90% (44% disagreement suggests convention ambiguity) | +3–6 pp (largest gain from pruning and minimal pairs) |
| amazon_reviews (5-star) | 60–70% | +1–3 pp; MAE improves more than accuracy |
| go_emotions (single-choice) | 55–70% | +1–3 pp |

Overall = Σ w_d·acc_d. Example: if 20% of items are subjective at 0.62, the other 80% must average (0.85 − 0.124)/0.8 ≈ **90.8%** for an 85% overall. **My forecast is 81–83% (central) and 84% (optimistic) on the internal calib mix.** The official typed-decisions test is a different matter. Its in-calib slice (n = 270) sits at 0.783 with a 95% interval of about ±4.9 pp, so a gate at ≥0.85 is within noise of 0.80–0.90 true accuracy unless the test slice is large. Its composition and labelling conventions were not verified in this research.

### 3.7 Experiment plan (T4; ~12–15 min per run, 3 seeds each unless noted)

| ID | Change | Question answered | Runs | GPU-h |
|---|---|---|---|---|
| E0 | v1 reproduction | Seed variance baseline | 3 | 0.7 |
| E1 | 5-fold out-of-fold students | Inputs for cleanlab and selection | 5 | 1.0 |
| E2 | Arbitrated targets (R1–R3, R5), no pruning | Value of the frontier soft mass | 3 | 0.7 |
| E3 | E2 + R4 pruning | Value of label-error removal | 3 | 0.7 |
| E4 | E3 + SORD for score items | Ordinal targets | 3 | 0.7 |
| E5a/b/c | E4 + minimal pairs, n = 3/6/10 | Neighbour count | 9 | 2.3 |
| E6 | Best E5 + auxiliary span head | Rationale-as-auxiliary | 3 | 0.8 |
| E7 | Best + epochs 5 and 8 | Plateau shift | 6 | 2.5 |
| E8 | Continued from v1: replay 50%, KL anchor 0.5, LLRD 0.95, ± L2-SP | Continued vs scratch | 4 | 0.8 |
| E9 | Fine-tune ettin-encoder-400m as an offline third teacher | Does a big-encoder teacher beat API labels? | 1–2 | 2–3 |
| E10 | Greedy soup of the best 5–8 + temperature scaling + INT8 export | Final candidate | — | 0.3 |
| **Total** | | | | **≈13–15 GPU-h** (half a weekly Kaggle quota) |

**Metrics to log per (dataset × primitive × option-count) bucket:**
- accuracy with a Wilson 95% CI
- soft-CE against both gold and arbitrated targets
- Brier score
- ECE (15 bins), before and after temperature scaling
- MAE for score items
- **permutation flip rate** (share of items whose argmax changes under 3 random option permutations; v1's reference is a ~2e-7 probability shift)
- under-confidence rate p(G) < 0.5·p_F(G)
- accuracy on the R4-pruned subset (monitors whether pruning hurts convention-matching)
- the FP32 vs INT8 accuracy delta, which must be ≤ 0.3 pp
- p50/p95 CPU latency at 0.1 vCPU

---

## Recommendations

**Evidence-backed:**
1. Fix the calib leakage first: split into calib-dev and calib-holdout, and never generate from either holdout or test.
2. Make out-of-fold cleanlab plus frontier verification the core intervention, and prune indefensible gold rather than flipping it.
3. Replace the flat 0.5/0.5 blend with confidence- or entropy-adaptive hard/soft mixing, plus a gold-margin floor.
4. Add verified LLM minimal pairs for the failure types, filtered blind by a second model family.
5. Use SORD-mixed targets for star ratings, and frontier distributions only as an auxiliary term on subjective buckets.
6. Ship a greedy soup of from-scratch seeds with post-hoc temperature scaling.

**Judgement calls (unverified for this exact setting):**
- 6 neighbours per seed as the default.
- The R1–R5 weights.
- The training-only evidence-span head.
- An ettin-400m third teacher.
- A $250 budget cap.
- Reporting macro-over-buckets as the selection metric.
- **Stop and reassess if E3 + E5 do not add at least +2 pp on calib-holdout.** That would mean the remaining errors are mostly gold noise.

## Caveats

- **API prices come from third-party aggregators, and some disagree.** For example, one source lists a "Claude Haiku 5.5" released October 7, 2026 at $0.10/$0.50, and other listings look inconsistent. [growthcab](https://www.growthcab.com/claude-opus-api-pricing) Treat the cost tables as estimates and confirm on official pricing pages.
- **Many forgetting numbers come from vision models or generative LLMs, not encoder classifiers.** That applies to L2-SP, WiSE-FT, the replay ratios and SDFT. The 25% replay figures were not fully verified against the paper's table.
- **Several 2026 arXiv items were seen only as titles or snippets** (2609.09702, 2604.27345, 2609.10996), and their claims are reported as stated.
- **I could not verify the official LocalLLaMA/typed-decisions split** (its composition and label conventions) or the Ettin results-table column semantics.
- **GoEmotions and Amazon ceilings in the bucket model are my estimates**, informed by the cited baselines, not measured oracle accuracies on your splits.