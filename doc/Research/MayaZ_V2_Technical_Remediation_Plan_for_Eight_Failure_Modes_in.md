# MayaZ V2: Technical Remediation Plan for Eight Failure Modes in 17M–68M Ettin-Based ONNX Decision Encoders

Most of MayaZ V1's eight failures come from two structural defects rather than from model size, and both can be fixed within the 17M–68M budget. First, the decision head has no separate model of the label prior, so it lets template, lexical overlap and option count set the answer and the confidence. Second, the inference graph computes attention densely, rebuilding the full L×L score matrix even in sliding-window layers and re-encoding the state for each tournament sub-list. The ONNX/runtime work (failure modes 3, 4 and 8) gives the most leverage for the least compute and should come first. Training-side debiasing (1, 2, 5, 7) can then be done together in one V2 fine-tune on Kaggle T4s, with no new parameters beyond a few thousand scalars and segment vectors.

## TL;DR

- **Fix the runtime and the tournament first; it costs almost no GPU time.** Stop the state from attending to options, so the state's per-layer K/V can be cached and every option scored against it. This makes each option logit a pointwise score, so one softmax over all K concatenated logits gives the exact global distribution. It replaces the re-encoding tournament (6.3 s at K=256) with a fitted temperature T(K) = T₀·K^b per primitive. Separately, replace the dense attention export with banded local attention plus query-chunked global attention. Run ORT with `enable_mem_pattern=False`, a bucketed arena with shrinkage, and admission control. Together these should keep 32M/68M under 512 MB at 2,048 tokens.
- **Treat prior collapse, negation and wording sensitivity as one bias problem.** Train with per-template logit adjustment (Menon et al. 2021) and a product-of-experts / confidence-regularisation objective against a bag-of-words + overlap bias model (Clark et al. 2019; Utama et al. 2020). Add minimal-pair data from the PAWS and CondaQA train splits, plus a group-consistency loss across paraphrase, swap and negation edits. Distillation from Kev-4B already exists, so confidence regularisation slots straight into the soft cross-entropy.
- **Build one zero-extra-pass rejection gate.** Combine K-normalised energy, max-logit, cosine kNN distance on the pooled state, and a tokenizer fragment-rate feature in a small logistic model. Train it with outlier exposure and explicit "none of these" items. Add a 513-parameter injection head and segment embeddings (ISE-style) for prompt injection. Ettin was pretrained to roughly 8k positions, so long context needs a length-curriculum fine-tune plus retrieval/MIL aggregation, not RoPE interpolation.

---

## Grounding facts used throughout

- **[Evidence] Ettin architecture.** The Ettin suite (Weller et al., "Seq vs Seq", arXiv:2507.11412, ICLR 2026) uses these encoder shapes:
  - 17M: 7 layers, hidden 256, 4 heads. [huggingface](https://huggingface.co/jhu-clsp/ettin-encoder-68m) [iclr](https://proceedings.iclr.cc/paper_files/paper/2026/file/e78aee320c3467fcb3c5948547d9851d-Paper-Conference.pdf)
  - 32M: 10 layers, hidden 384, 6 heads. [huggingface](https://huggingface.co/jhu-clsp/ettin-encoder-68m) [iclr](https://proceedings.iclr.cc/paper_files/paper/2026/file/e78aee320c3467fcb3c5948547d9851d-Paper-Conference.pdf)
  - 68M: 19 layers, hidden 512, 8 heads. [huggingface](https://huggingface.co/jhu-clsp/ettin-encoder-68m) [iclr](https://proceedings.iclr.cc/paper_files/paper/2026/file/e78aee320c3467fcb3c5948547d9851d-Paper-Conference.pdf)
  - Head dimension is 64 in all three.
- **[Evidence] 68M config.** The published `ettin-encoder-68m` config lists intermediate_size 768, `global_attn_every_n_layers: 3`, `local_attention: 128`, `global_rope_theta: 160000` and `max_position_embeddings: 7999`. [huggingface](https://huggingface.co/api/resolve-cache/models/jhu-clsp/ettin-encoder-68m/ac19ae4bc51093b31c475665ac872a936d056cc2/config.json?%2Fjhu-clsp%2Fettin-encoder-68m%2Fresolve%2Fmain%2Fconfig.json=&etag=%22b8f534110f9388ee7e9054dfeb71e26a86356cd3%22)
- **[Evidence] ModernBERT attention.** ModernBERT (Warner et al., arXiv:2412.13663, ACL 2025) runs "every third layer [with] global attention with a RoPE theta of 160,000 and the remaining layers use a 128 token, local sliding window attention with a RoPE theta of 10,000". It extends context to 8,192 by raising the global theta. [arxiv](https://arxiv.org/pdf/2412.13663)
- **[Judgement] Layer counts.** With global layers at indices 0, 3, 6, …, the 17M, 32M and 68M models have 3, 4 and 7 global layers.
- **[Judgement] Embedding share.** Embeddings take a large share of parameters: 50,368 × d gives 12.9M (17M model), 19.3M (32M) and 25.8M (68M). That is 77 MB fp32 on the 32M, which matters for failure mode 8.

---

## 1. Binary prior collapse and lexical-overlap shortcuts

### (a) Diagnosis
- **The yes-bias is template-dependent, not global.** PAWS gets "yes" 87–96% of the time against 44.5% gold, while the multi-label "does X apply?" template gets "yes" only 2–4% against 40% gold. One global bias term cannot fix both, so the prior must be modelled per template (type × template id).
- **The model scores overlap, not structure.** Same-bag-of-words reorderings get "yes" 94–96% of the time against 37.5% gold. Balanced accuracy is 0.50–0.53.
- **The hedging is likely an artefact.** A P(yes) standard deviation of 0.04–0.11 means the binary logit margin rarely exceeds about ±0.45.
  - [Judgement] First check whether the fitted temperature for (noul, bucket 2) hit the 5.0 clamp. Also check whether Kev-4B soft labels for these templates are themselves near 0.5. Either would produce the 93–100% mass in [0.2, 0.8] without any representational failure.

### (b) Literature
- **[Evidence] PAWS** (Zhang et al., NAACL 2019, aclanthology.org/N19-1131):
  - 108,463 human-labelled pairs. [aclanthology](https://aclanthology.org/N19-1131/)
  - The abstract of Zhang, Baldridge & He (arXiv:1904.01130) says state-of-the-art models trained on existing datasets have "dismal performance on PAWS (<40% accuracy)"; in the paper body, BERT trained on QQP scores over 90% on QQP but about 33% on PAWS_QQP. [aclanthology](https://aclanthology.org/N19-1131.pdf)
  - Per the same abstract, "including PAWS training data for these models improves their accuracy to 85% while maintaining performance on existing tasks" (about 12k PAWS_QQP training pairs).
  - PAWS-QQP has 11,988 training pairs and 677 dev/test pairs at 31.3% "yes". [github](https://github.com/google-research-datasets/paws)
  - PAWS-X (arXiv:1908.11828) adds 23,659 human-translated evaluation pairs. [arxiv](https://arxiv.org/abs/1908.11828)
- **[Evidence] HANS** (McCoy et al., ACL 2019, arXiv:1902.01007) defines the lexical-overlap, subsequence and constituent heuristics. Recent work still uses HANS and PAWS as the out-of-distribution tests for shortcut mitigation (e.g., READ, arXiv:2305.17627; Shortcut Suite, arXiv:2410.13343). [arxiv](https://arxiv.org/pdf/2305.17627) [arxiv](https://arxiv.org/pdf/2410.13343)
- **[Evidence] Utama et al. 2020:**
  - "Mind the trade-off" (ACL 2020, arXiv:2005.00315) introduces confidence regularisation: self-distillation where the teacher's distribution is scaled by the bias model's confidence. It improves out-of-distribution accuracy while keeping in-distribution accuracy. [arxiv](https://arxiv.org/pdf/2306.01907)
  - "Towards Debiasing NLU Models from Unknown Biases" (Utama, Moosavi & Gurevych, EMNLP 2020, arXiv:2009.12303) presents a "self-debiasing framework that prevents models from mainly utilizing biases without knowing them in advance", letting existing methods "retain the improvement on the challenge datasets"; per a follow-up paper (arXiv:2109.02071), its bias model is "a model trained on a tiny fraction (<1%) of the training data for few epochs".
- **[Evidence] Menon et al.**, "Long-tail learning via logit adjustment" (ICLR 2021, arXiv:2007.07314), gives post-hoc and in-loss logit adjustment. [catalyzex](https://www.catalyzex.com/paper/arxiv:2007.07314)
- **[Evidence, from prior knowledge, not re-fetched] Clark et al.** "Don't Take the Easy Way Out" (EMNLP 2019, arXiv:1909.03683) defines product-of-experts (PoE) and learned-mixin(+H).

### (c) Proposals

**P1.1 Per-template logit adjustment (zero parameters at inference, one scalar per template in training).**
- For noul, write the logit as $z(x)=z_{\text{content}}(x)+b_{t}$ with a learnable scalar $b_t$ per template $t$.
- Train with the logit-adjusted soft cross-entropy:
$$\mathcal{L}_{LA}=-\sum_{y\in\{0,1\}} q_y \log\frac{\exp(z_y+\tau\log\pi_{t,y})}{\sum_{y'}\exp(z_{y'}+\tau\log\pi_{t,y'})},\quad \tau=1$$
  - $q$ is the teacher/gold target.
  - $\pi_{t,y}$ is the template's training label prior.
- At inference, drop the adjustment (Menon's in-loss form). For a known deployment prior $\pi^*_t$, add $\log\frac{\pi^*_t}{1-\pi^*_t}$ to the yes-logit.
- In ONNX this is one `Gather` on a template-id input plus an `Add`.

**P1.2 Bias-product debiasing against a bag-of-words / overlap expert.**
- Train the bias model $b(x)$ as a logistic regression on hand-built features:
  - unigram/bigram Jaccard
  - "same multiset of tokens" flag
  - longest-common-subsequence ratio
  - length difference
  - negation-cue count difference
  - template id
- Fit it on the same training mixture.
- Use learned-mixin+H (Clark et al.), training only the main model:
$$\log \hat p(y|x)=\log p_\theta(y|x)+g(x)\log p_b(y|x),\quad g(x)=\mathrm{softplus}(w^\top h_{\text{pool}}+c)$$
$$\mathcal{L}=\mathrm{CE}(\mathrm{softmax}(\log\hat p),q) + \lambda_H\, H\!\big(\mathrm{softmax}(g(x)\log p_b)\big),\ \lambda_H\in[0.05,0.2]$$
- Only $p_\theta$ is exported. The gate $w$ costs d+1 parameters during training only.

**P1.3 Confidence regularisation on the Kev-4B targets.** This is the most natural fit, because V1 is already pure distillation.
- Replace the teacher target $q$ with a bias-scaled target:
$$\tilde q_j=\frac{q_j^{\,1-\beta}}{\sum_k q_k^{\,1-\beta}},\quad \beta=p_b(y^{gold}|x)$$
- Examples the bias model already gets right are softened, which removes the gradient pull towards overlap. Unlike PoE, this keeps in-distribution accuracy (Utama et al. 2020).

**P1.4 Counterfactual minimal pairs and swap contrast.**
- **Data:** PAWS-Wiki labelled train plus PAWS-QQP train (11,988), capped at 15k items, about 12% of the V2 mixture. Add 6k synthetic minimal pairs built from the existing paraphrase, NLI and boolq train items:
  - argument swap ("X to Y" → "Y to X")
  - role swap of the subject and object of the main verb
  - quantifier swap ("all" ↔ "some")
  - Kev-4B relabels each pair; keep only pairs where the teacher's label flips with confidence above 0.8.
- **Loss:** for each anchor A with a positive B⁺ (paraphrase) and a scrambled negative B⁻:
$$\mathcal{L}_{swap}=\max\big(0,\ m-(z_{yes}(A,B^+)-z_{yes}(A,B^-))\big),\ m=2.0$$
- **Balance:** within every template, sample batches so the realised yes-rate is 0.5 ± 0.05.

**P1.5 Hedging-band control.**
- Where the teacher is confident ($|q_{yes}-0.5|>0.3$) and agrees with gold, sharpen the target: $q'=\alpha\,\mathrm{onehot}+(1-\alpha)q$ with $\alpha=0.5$.
- Add a band penalty on the student:
$$\mathcal{L}_{band}=\mathbb{1}[|q_{yes}-0.5|>0.3]\cdot\mathrm{ReLU}(0.3-|p_{yes}-0.5|)^2$$
- Refit temperatures afterwards, and log every bucket that hits the clamp.

**Combined noul loss:** $\mathcal{L}=\mathcal{L}_{LA}(\tilde q)+0.5\,\mathcal{L}_{swap}+0.1\,\mathcal{L}_{band}$.

### (d) Expected effect and verification
- **[Judgement] Targets.**
  - PAWS-style balanced accuracy of 0.70–0.80. PAWS's own result (<40% → 85% with in-domain training data, per Zhang, Baldridge & He's abstract) is the upper reference, and a 17M–68M model will sit below it.
  - Yes-rate within ±5 points of gold per template.
  - P(yes) standard deviation above 0.3.
- **Dev metrics** (on train-split hold-outs only):
  - balanced accuracy
  - |predicted yes-rate − gold| per template
  - yes-rate on swap-generated negatives
  - fraction of mass in [0.2, 0.8]
- Run the sealed halves once, at the end.

### (e) ONNX/CPU feasibility
P1.1 adds a Gather and an Add. P1.2, P1.3 and P1.5 are training-only. Inference cost is unchanged.

---

## 2. Negation insensitivity

### (a) Diagnosis
- CondaQA accuracy is 0.38–0.45, against 0.33 chance.
- Only 7.5–9.8% of edit groups are fully correct.
- The 17M model has 6% "don't know" recall and a 0.61 yes-rate against 0.46 gold.
- The model treats negated and affirmative passages as near-identical bags of words. On top of that, a yes-prior and a suppressed abstain class are added (the same mechanism as failure mode 1).

### (b) Literature
- **[Evidence] CondaQA** (Ravichander et al., EMNLP 2022, arXiv:2211.00295):
  - 14,182 QA pairs with over 200 negation cues. [liner](https://liner.com/review/condaqa-contrastive-reading-comprehension-dataset-for-reasoning-about-negation)
  - Edit types: paraphrase, scope and affirmative. [arxiv](https://arxiv.org/pdf/2502.07717)
  - Per Ravichander, Gardner & Marasović, "The best performing model on CONDAQA (UnifiedQA-v2-3b) achieves only 42% on our consistency metric, well below human performance which is 81%."
  - The dataset "cannot be solved by models relying solely on questions, edit types, or cues". [arxiv](https://arxiv.org/pdf/2502.07717)
- **[Evidence] Hosseini et al.** (NAACL 2021) train BERTNOT with an unlikelihood objective on negated generic sentences. This cuts top-1 error on negated LAMA to 4%. [semanticscholar](https://www.semanticscholar.org/paper/Understanding-by-Understanding-Not:-Modeling-in-Hosseini-Reddy/408cc1103ab953a26c7071ffd9ce808469f77a01)
- **[Evidence] Rezaei & Blanco** (University of Arizona, arXiv:2502.07717, "Making Language Models Robust Against Negation") propose two self-supervised negation pre-training tasks, Next Sentence Polarity Prediction (NSPP) and a polarity-reversed NSP variant, over a dataset of "≈6.4M samples"; these "yield between 1.8% and 9.1% improvement on CondaQA" for BERT/RoBERTa and also improve eight other negation benchmarks.
- **[Evidence] Affixal cues** (arXiv:2609.13685, 2026) report that affixal negation cues ("un-", "in-") give better negation understanding when used in pre-training. [arxiv](https://arxiv.org/pdf/2609.13685)
- **[Evidence] Hossain et al. 2020** (cited in TINA, Findings EMNLP 2022) find that only 7.16% of SNLI sentences, 22.63% of MNLI and 1.19% of RTE contain negation, whereas "Negation is present in approximately 25% of English sentences (Hossain et al., 2020)" (as cited by Rezaei & Blanco), so SNLI and RTE heavily under-represent negation relative to general English.
- **[From prior knowledge, not re-fetched]** NegBERT (Khandelwal & Sawant, arXiv:2001.02885) and "This is not a Dataset" (García-Ferrero et al., EMNLP 2023).

### (c) Proposals

**P2.1 Negation-cue-focused continued MLM.** Run this before the decision fine-tune, at about 0.5–1 T4-hour for 68M.
- Corpus: 2–5M sentences sampled from the Rezaei & Blanco negation corpus or Wikipedia, filtered to sentences containing a cue from the CondaQA cue lexicon plus a list (not, never, no longer, unless, except, without, neither, fail to, lack of, un-/in-/dis- affixes).
- Masking: mask cue tokens with probability 0.5, other tokens with 0.15.
- Add a Hosseini-style unlikelihood term on negated generics:
$$\mathcal{L}_{UL}=-\sum_{w\in \mathcal{W}_{false}}\log\big(1-p_\theta(w\,|\,x_{\neg})\big)$$
  - $\mathcal{W}_{false}$ are the tokens that complete the affirmative fact.

**P2.2 Group-consistency regularisation on CondaQA train groups.**
- A group $G=\{x_o,x_p,x_s,x_a\}$ is the original, paraphrase, scope edit and affirmative edit.
- For pairs whose gold labels agree (always true for original/paraphrase):
$$\mathcal{L}_{agree}=\tfrac12\big[\mathrm{KL}(p_i\|p_j)+\mathrm{KL}(p_j\|p_i)\big]$$
- For pairs whose gold labels differ:
$$\mathcal{L}_{differ}=\mathrm{ReLU}\big(m-[\log p_i(y_i)-\log p_i(y_j)]\big)+\mathrm{ReLU}\big(m-[\log p_j(y_j)-\log p_j(y_i)]\big),\ m=1.0$$
- Full loss: $\mathcal{L}_{neg}=\mathrm{CE}+0.5\mathcal{L}_{agree}+0.5\mathcal{L}_{differ}$.
- Put the whole group in one batch: 4 sequences, the same question, and the existing option layout.

**P2.3 Training-only negation-scope tagging head.**
- A linear d→3 head (BIO over scope) on token states, trained with weight 0.2.
- Parameter cost: 771 (17M), 1,155 (32M), 1,539 (68M). It is dropped at export.
- Data: silver scopes from a rule/NegBERT tagger run over the CondaQA and boolq passages, plus the public *SEM-2012 ConanDoyle-neg and SFU Review scope corpora, after a licence check.

**P2.4 Counterfactual negation augmentation.**
- Take boolq, snli and cfpb train items and insert or remove cues ("is"→"is not", "has"→"no longer has", "X"→"X except Y", "with"→"without", "always"→"unless …").
- Kev-4B relabels each item. Keep only pairs where the label flips or the item becomes "don't know" with teacher confidence above 0.8.
- Target 8k pairs.

**P2.5 Restore the abstain class.**
- Apply logit adjustment (P1.1) to the three-way {yes, no, don't know} head with CondaQA's train prior.
- Add class-balanced weights $w_c\propto n_c^{-0.5}$ on "don't know".

**Data ratio [Judgement].** Negation material should be about 10% of the V2 mixture:
- all CondaQA train groups
- 8k counterfactual pairs
- boolq/snli originals re-used as anchors

### (d) Expected effect and verification
- **[Judgement]** Rezaei & Blanco report 1.8–9.1% CondaQA gains from negation pre-training, and consistency losses directly target the group metric. Realistic V2 targets: CondaQA accuracy of 0.50–0.55, and group consistency rising from about 9% to 15–25%. The best UnifiedQA-3B got 42%, so the 17M–68M ceiling is lower.
- **Verify** on a held-out slice of CondaQA *train* groups. Report:
  - accuracy
  - consistency per edit type
  - "don't know" recall
  - yes-rate gap

### (e) ONNX/CPU feasibility
All of these are training-side. Export is unchanged.

---

## 3. Long-context truncation (ContractNLI)

### (a) Diagnosis
- ContractNLI contracts have a median of 1,967 tokens; 98% are truncated at 512 positions.
- Accuracy tracks the fraction read: about 0.7 when the whole contract is read, about 0.4 when under half is read.
- When the evidence is cut off, the model correctly defaults to "not mentioned", which explains the 79–90% NM answers and near-zero contradiction recall.
- This is an information-access failure first and a modelling failure second.

### (b) Literature
- **[Evidence] ContractNLI** (Koreeda & Manning, Findings EMNLP 2021, arXiv:2110.01799):
  - It is a three-way task (entailment / contradiction / not mentioned) with span-level evidence. [gabormelli](https://www.gabormelli.com/RKB/Koreeda_&_Manning,_2021a)
  - It reports that most documents (86%) exceed BERT's context. [arxiv](https://arxiv.org/pdf/2110.01799)
  - Its Span NLI BERT treats evidence finding as multi-label span classification with context segmentation. [github](https://stanfordnlp.github.io/contract-nli/)
  - Giving models oracle spans "substantially improves NLI performance, notably the F1 score of CONTRADICTION". [gabormelli](https://www.gabormelli.com/RKB/Koreeda_&_Manning,_2021a)
- **[Evidence] Ettin/ModernBERT context.** Ettin encoders carry `max_position_embeddings: 7999`, and ModernBERT-style models extend to 8k with global theta 160,000. [huggingface](https://huggingface.co/api/resolve-cache/models/jhu-clsp/ettin-encoder-68m/ac19ae4bc51093b31c475665ac872a936d056cc2/config.json?%2Fjhu-clsp%2Fettin-encoder-68m%2Fresolve%2Fmain%2Fconfig.json=&etag=%22b8f534110f9388ee7e9054dfeb71e26a86356cd3%22) [huggingface](https://huggingface.co/cross-encoder/ettin-reranker-68m-v1) The backbone has already seen long positions, so RoPE PI/NTK/YaRN rescaling is not needed up to about 8k.
- **[Evidence] YaRN** (Peng, Quesnelle, Fan & Shippole, Nous Research/EleutherAI, arXiv:2309.00071) is relevant only beyond the pretrained window. On LLaMA models it is reported as "requiring 10x less tokens and 2.5x less training steps than previous methods".

### (c) Proposals

**P3.1 Length-curriculum continued fine-tuning (no RoPE change).**
- Stage A (512 → 1,024):
  - 30% of steps
  - all existing data
  - plus "needle" items: short train items whose decisive sentence is embedded at a uniformly random position inside 500–900 tokens of distractor text from other train documents
- Stage B (1,024 → 2,048):
  - 40% of steps
  - ContractNLI train documents windowed at 2,048
  - plus needle items at 2,048
- Stage C (2,048 → 4,096):
  - 30% of steps
  - 68M only, if memory allows (see P3.4)
- Keep 50% short items in every stage to protect short-input accuracy. Keep the global theta at 160,000.
- [Judgement] Do not change local-layer RoPE. Note that the 68M HF config lists `local_rope_theta: 160000`, unlike ModernBERT's 10,000. [huggingface](https://huggingface.co/api/resolve-cache/models/jhu-clsp/ettin-encoder-68m/ac19ae4bc51093b31c475665ac872a936d056cc2/config.json?%2Fjhu-clsp%2Fettin-encoder-68m%2Fresolve%2Fmain%2Fconfig.json=&etag=%22b8f534110f9388ee7e9054dfeb71e26a86356cd3%22) Read the value from the checkpoint and do not assume it.

**P3.2 Retrieve-then-decide** (works even without P3.1, and is the first thing to ship).
- Split the contract into sentences.
- Score each sentence against the hypothesis with BM25 plus the 17M encoder's cosine similarity (mean-pooled, same ONNX session, rank fusion $r=\frac{1}{60+r_{BM25}}+\frac{1}{60+r_{emb}}$).
- Pack the top-scoring sentences, in document order, into a 1,024-token budget, plus a 96-token head (definitions, parties).
- This mirrors the ContractNLI finding that oracle spans lift contradiction F1 the most. [gabormelli](https://www.gabormelli.com/RKB/Koreeda_&_Manning,_2021a)

**P3.3 MIL window aggregation for full coverage.**
- Use windows of W = 1,024 tokens with stride 768.
- For the three-way task, pool per-class window logits with log-sum-exp at a learned temperature $\rho$:
$$s_c=\rho\log\frac{1}{N}\sum_{w=1}^{N}\exp(z_{w,c}/\rho)$$
- Train end-to-end on whole documents as a bag with only the document label (multiple-instance learning, MIL).
- Avoid plain noisy-OR $P=1-\prod_w(1-p_w)$ for noul, because it inflates with the number of windows N. If you need it, use the length-normalised form $1-\prod_w(1-p_w)^{1/\sqrt N}$.
- For "contradiction", add a rule: if the max-window P(C) exceeds τ_C (fitted), output C, even if other windows say NM.

**P3.4 Memory arithmetic and attention restructuring.**
- Eager attention in ONNX materialises scores of shape [B, H, L, L] in fp32. The memory per live score tensor per layer is
$$M_{attn}=c\cdot B\cdot H\cdot L^2\cdot 4\ \text{bytes}$$
  - $c$ is the number of simultaneously live L×L tensors: QKᵀ, the mask-add result and the softmax output, so $c\approx2$–$3$.
- [Judgement, the critical point] The HF ModernBERT eager/SDPA path implements the 128-token sliding window as an additive mask over the full L×L matrix. After export, local layers therefore cost exactly as much memory as global layers, and the window saves nothing on CPU.

Per-tensor score size (one L×L tensor, all heads, B=1, fp32):

| L | per head | 17M (H=4) | 32M (H=6) | 68M (H=8) |
|---|---|---|---|---|
| 1,536 (V1 cap) | 9.4 MB | 37.7 MB | 56.6 MB | 75.5 MB |
| 2,048 | 16.8 MB | 67 MB | 101 MB | 134 MB |
| 4,096 | 67.1 MB | 268 MB | 403 MB | 537 MB |

- With c = 3 at L = 1,536, 68M needs about 226 MB just for scores, plus two 9.4 MB fp32 masks. Add Python/ORT (about 100–150 MB), the weights, and arena power-of-two rounding: a 226 MB request extends a kNextPowerOfTwo arena by 256 MB. This roughly explains the 820 MB peak.
  - [Judgement] Also verify that the weight-only INT8 graph is not constant-folded back into fp32 initializers at session creation. Compare RSS right after `InferenceSession()` with the file size.
- **Mitigations,** listed in the order to apply them:
  1. **Banded local attention in-graph.**
     - Reshape Q to [H, L/128, 128, 64].
     - Build K/V for blocks {b−1, b, b+1} by Pad + Concat of shifted views, giving [H, L/128, 384, 64].
     - Use a fixed 128×384 band mask.
     - Memory is $c\cdot H\cdot L\cdot 384\cdot 4$. For 68M at L = 4,096 with c = 2 that is 100 MB, against 1,074 MB dense.
     - This uses only Reshape/Pad/Slice/MatMul, so it is deterministic.
  2. **Query-chunked global attention.**
     - Wrap global layers in an ONNX `Loop` over query chunks of C = 256 (or unroll statically for fixed buckets).
     - Memory is $c\cdot H\cdot C\cdot L\cdot4$, which is 67 MB for 68M at L = 4,096 with c = 2.
     - Results are bit-identical to unchunked because each row's softmax is independent.
  3. **ORT contrib MultiHeadAttention.**
     - [Evidence, community-reported] Recent ORT CPU `MultiHeadAttention` has a flash-style tiled path gated on a detected L2 cache size above 0 (issue #33196, ORT 1.30; v1.29 release notes on Linux Arm64 L2 detection). [github](https://github.com/microsoft/onnxruntime/issues/33196) [github](https://github.com/microsoft/onnxruntime/releases/tag/v1.29.0)
     - The flash path is not confirmed for 1.23.2 on x86. A sliding-window mask passed as `attention_bias` would reintroduce L×L, so use MHA only for the global layers, and only after measuring.
  4. **Decouple maximum sequence length from maximum positions.** Bucket at {512, 1,024, 2,048} (and 4,096 for 68M offline/batch use only).
  5. **Keep fp32 activations.** fp16 activations on x86 CPU EP are mostly not supported by kernels, and casts add copies.
     - [Judgement] Store cached K/V for P4 in fp16, and cast back to fp32 per layer.

### (d) Expected effect and verification
- **[Judgement]** Retrieval alone should move ContractNLI accuracy from about 0.4 toward the 0.6–0.7 "read in full" regime, and contradiction recall above 0.3. Training at 2k with MIL should add a further few points.
- **Verify** by read-fraction bucket: <50%, 50–99%, 100%. Report:
  - accuracy
  - per-class recall
  - NM-rate
  - peak RSS per bucket
- Use ContractNLI train/dev only for development; the sealed halves stay untouched.

### (e) ONNX/CPU feasibility
- Banded and chunked attention are deterministic and keep 68M at 2,048 within roughly 250–350 MB total.
- Latency on 0.1 vCPU stays high. [Judgement] On the Render free tier, serve long documents with 17M retrieval plus a 32M decision at ≤1,024 tokens, and reserve 68M/4k for paid or offline use.

---

## 4. Wide candidate sets and tournament drift

### (a) Diagnosis
- Accuracy falls roughly linearly in log K: about −7 points per doubling, from 0.934 at K=2 to 0.439 at K=256. ECE rises from 0.018 to 0.144.
- Two separable causes:
  1. **Single-temperature miscalibration across K.** The confidence of the argmax naturally shrinks with K; a K-independent T over-sharpens or under-sharpens.
  2. **Non-comparable logits across sub-lists.** The tournament re-encodes the state with different option sets, so logits from different sub-lists live on different scales. Multiplying conditional probabilities across rounds then leaks mass.
- The near-distractor penalty (9–20 points) and the finance collapse (0.19–0.23 at K=64) indicate missing hard-negative training.

### (b) Literature
- **[Evidence] Dirichlet calibration** (Kull et al., NeurIPS 2019, arXiv:1910.12656) is a natively multiclass calibrator that generalises beta calibration. It includes off-diagonal regularisation and the matrix-scaling family. [arxiv](https://arxiv.org/pdf/2511.03685) [semanticscholar](https://www.semanticscholar.org/paper/Beyond-temperature-scaling:-Obtaining-multiclass-Kull-Perello-Nieto/d4691aef27ae3c768b90c34ca5d8521d202eb47c)
  - Matrix/Dirichlet maps assume a fixed class set, so for variable-K option lists they apply only to fixed label spaces (e.g., banking77 intents), not to free option lists.
- **[From prior knowledge]**
  - ListNet (Cao et al., ICML 2007)
  - ListMLE (Xia et al., ICML 2008)
  - LambdaRank (Burges et al.)
  - Luce choice axiom / Plackett–Luce

### (c) Proposals

**P4.1 Shared-state encoding (architectural; the root fix).**
- Change the attention mask so state/question tokens do not attend to option tokens. Options attend to state and themselves, and still not to each other.
- Export two graphs:
  - (i) `encode_state(state_ids) → {K_l, V_l}` for l = 1..N_layers, plus the pooled state.
  - (ii) `score_options(option_ids_chunk, K, V) → logits` with the boundary pointer readout.
- Each option logit $s_i=f(\text{state},o_i)$ is then pointwise, so the global distribution over all K options is exact:
$$P(i\,|\,\mathcal{O})=\frac{\exp(s_i/T(K))}{\sum_{j=1}^{K}\exp(s_j/T(K))}$$
  - It is computed by streaming options in chunks of ≤64 and keeping a running log-sum-exp.
- Permutation invariance is preserved exactly.
- Cache cost per layer is $2\cdot L_s\cdot d$. For 68M at L_s = 512 that is 19 × 2 × 512 × 512 × 4 B = 39.8 MB fp32 (19.9 MB fp16). At L_s = 1,536 it is 119.5 MB fp32 (60 MB fp16).
- Latency at K=256 drops from 256/64 sub-lists × (state + options) to 1 × state + Σ options.
  - [Judgement] Expect an estimated 6.3 s → about 1.5–2.5 s on 68M.
- Trade-off: the state can no longer condition on the option set. [Judgement] This costs little for choice tasks, because options already cannot see each other. Measure it at K=2–8, where V1 is strong.

**P4.2 If V1's architecture is kept: correct sub-list combination.**
- Under the Luce axiom, $P(i|\mathcal{O})=P(i|S_a)\cdot P(S_a|\mathcal{O})$ with
$$P(S_a|\mathcal{O})=\frac{\exp(\mathrm{LSE}_{j\in S_a}s_j)}{\sum_b\exp(\mathrm{LSE}_{j\in S_b}s_j)}$$
  - That is: concatenate logits and take one softmax.
  - Do not multiply winner probabilities across rounds.
- Scales differ across sub-lists, so add a fixed anchor option (e.g., a canonical neutral string) to every sub-list. Use $s_i-s_{anchor}^{(a)}$ as the comparable logit.
  - [Judgement] This uses the anchor as a Bradley–Terry reference.
- Topology choice:
  - Use single-elimination over sub-lists of 64 with the top-8 of each sub-list advancing to a final. This beats round-robin or Swiss when n·log n re-encodes are unaffordable.
  - Swiss is only useful when pairwise comparisons are cheap, which they are not here.

**P4.3 Cascade: prune with 17M, decide with 68M.**
- The 17M model scores all K options with P4.1 and keeps the top M, chosen on dev so that recall@M ≥ 0.98. [Judgement] M = 16 for K ≤ 256.
- The 68M model decides among those M.
- Expected accuracy ≈ recall@M × acc₆₈(M=16) ≈ 0.98 × 0.745 ≈ 0.73 at K=256, against 0.439 today. This is a [Judgement] upper-bound estimate that assumes independence.

**P4.4 K-dependent temperature and abstention.**
- Fit per primitive p:
$$\log T_p(K)=a_p+b_p\log K$$
  - Minimise NLL on a calibration split drawn from train hold-outs, with K resampled in {2, 4, …, 256}.
  - Clamp T to [0.3, 8].
- Per-K abstention threshold $t_{p,K}$: the smallest confidence such that selective accuracy ≥ target (e.g., 0.9) on the calibration split.
- Where the label space is fixed (intent sets), fit Dirichlet calibration (Kull et al.) with off-diagonal L2.

**P4.5 Listwise training with near distractors.**
- For each choice item, build K ∈ {8, 32, 64} candidate lists. Half the negatives are the nearest neighbours of the gold option (17M embedding cosine within the same dataset/topic, especially finance and cfpb). The rest are random.
- Loss: ListNet top-1 against the teacher, which is V1's soft cross-entropy over the full list, plus ListMLE on the teacher's ranking of the top 5:
$$\mathcal{L}_{ListMLE}=-\sum_{r=1}^{5}\Big[s_{\pi(r)}-\log\sum_{u\ge r}\exp(s_{\pi(u)})\Big]$$

### (d) Expected effect and verification
- **[Judgement]** P4.1 + P4.4 should bring ECE at K=256 below 0.05.
- P4.3 + P4.5 should lift K=64 accuracy from 0.600 toward 0.70+ and cut latency by 3×.
- **Verify** on a synthetic pressure set rebuilt from *train* items (the pressure benchmark itself is off-limits). Report:
  - accuracy, ECE and latency per K
  - near vs far distractor gap
  - finance slice

### (e) ONNX/CPU feasibility
- Two sessions or one graph with two entry points. K/V passes through as fp16 inputs.
- At L_s ≤ 1,024 and fp16 cache, 68M stays well under 512 MB.

---

## 5. Robustness to typos and slang

### (a) Diagnosis
- Combined noise costs 5–8 points and flips 20–23% of answers, while confidence on wrong answers stays around 0.6.
- With BPE, a typo shatters a word into rare fragments, so the representation shifts while the head stays confident. Nothing in training ties confidence to input corruption.

### (b) Literature
- **[From prior knowledge]**
  - BPE-dropout (Provilkov et al., ACL 2020, arXiv:1910.13267) reports better robustness to misspelled input.
  - Subword regularisation (Kudo, ACL 2018, arXiv:1804.10959).
  - R-Drop (arXiv:2106.14448).
  - SMART (arXiv:1911.03437).
  - FreeLB (arXiv:1909.11764).
  - CharBERT (arXiv:2011.01513).

### (c) Proposals

**P5.1 Two-view consistency training with a noise curriculum.**
- For each item, create a noisy view $\tilde x$ by applying, with per-token rate $r\sim U\{0.05,0.15,0.30\}$:
  - keyboard-adjacent substitution
  - deletion
  - transposition
  - duplication
  - slang lexicon swaps
  - article/auxiliary dropping
- Also apply BPE-dropout with p = 0.1 on 50% of noisy views. The HF `tokenizers` BPE model exposes a `dropout` parameter.
- Loss:
$$\mathcal{L}=\mathrm{CE}(p(x),q)+\mathrm{CE}(p(\tilde x),\tilde q)+\lambda\,\mathrm{JS}\big(\mathrm{sg}[p(x)]\,\|\,p(\tilde x)\big),\ \lambda=1.0$$
- The noise-aware target tempers the teacher by the corruption level:
$$\tilde q=\mathrm{softmax}\big(\log q/(1+\gamma r)\big),\ \gamma=2$$
  - This explicitly teaches confidence to drop under heavy noise.
- Add FreeLB/SMART-style embedding perturbation only if budget remains: K = 2 ascent steps, ε = 1e-2. It costs about 2× training compute.

**P5.2 Zero-pass noise feature for calibration.**
- Compute the fragment rate $\phi=\frac{\#\text{tokens that are non-initial subword pieces of words not in a 200k English wordlist}}{\#\text{words}}$ in the tokenizer at negligible cost.
- Use $T(x)=T_p(K)\cdot(1+\kappa\phi)$, with $\kappa$ fitted on noisy calibration data.
- Feed $\phi$ to the rejection gate (P6.4).

**P5.3 Optional character-aware embedding** [Judgement].
- Add hashed character-trigram embeddings to token embeddings: 2¹⁴ buckets × 64 dims plus a 64×d projection, about 1.06M + 64·d parameters.
- That is about 6% of the 17M model and 1.6% of the 68M. Only pursue it if P5.1 leaves a gap above 3 points. CharBERT itself is far over budget.

**P5.4 Serving-side spelling normalisation** [Judgement]. Run a SymSpell-style correction (a dictionary under 30 MB) only when φ is above a threshold. Log both paths.

### (d) Expected effect and verification
- **[Judgement]** Halve the clean→noisy drop to 2–4 points, cut the flip rate from 20–23% to about 10%, and bring wrong-answer confidence under noise down from 0.6 to about 0.45.
- **Verify** with a noise sweep on dev items. Report flip rate, accuracy, and ECE split by correctness.

### (e) ONNX/CPU feasibility
Training-only, except for φ (a Python-side count) and optional P5.3 (+1 Gather/Add).

---

## 6. Out-of-domain "forced fit" and the rejection gate

### (a) Diagnosis
- On unrelated text, 50–64% of answers still have confidence ≥0.5.
- "None of these" is picked only 43–57% of the time.
- Max-probability AUROC is 0.74–0.85.
- A masked softmax over K options must put mass on some option, and V1 never saw outlier states.

### (b) Literature
- **[Evidence] Energy score** (Liu et al., NeurIPS 2020, arXiv:2010.03759): [arxiv](https://arxiv.org/pdf/2010.03759)
  - "using the energy score reduces the average FPR (at TPR 95%) by 18.03% compared to the softmax confidence score" on CIFAR-10. [arxiv](https://arxiv.org/abs/2010.03759)
  - Energy can also be used as a trainable fine-tuning loss. [arxiv](https://arxiv.org/abs/2010.03759) [neurips](https://proceedings.neurips.cc/paper/2020/file/f5496252609c43eb8a3d147ab9b9c006-Paper.pdf)
- **[Evidence] Deep kNN** (Sun et al., ICML 2022, arXiv:2204.06507) uses the k-th nearest-neighbour distance on normalised penultimate features $z=\phi(x)/\|\phi(x)\|_2$. It finds that normalisation is key, and that kNN beats parametric Mahalanobis without assuming Gaussian features. [liner](https://liner.com/review/outofdistribution-detection-with-deep-nearest-neighbors) [arxiv](https://arxiv.org/pdf/2204.06507)
- **[From prior knowledge]**
  - Outlier Exposure (Hendrycks et al., ICLR 2019, arXiv:1812.04606)
  - Mahalanobis (Lee et al., NeurIPS 2018, arXiv:1807.03888)
  - Evidential deep learning (Sensoy et al., NeurIPS 2018, arXiv:1806.01768)

### (c) Proposals

**P6.1 K-normalised energy and max-logit.**
- For options with logits $s_{1..K}$:
$$E(x)=-T\log\frac{1}{K}\sum_{i=1}^{K}e^{s_i/T}$$
- The $1/K$ term removes the $\log K$ offset that would otherwise make energy depend on list size. This matters given failure mode 4.
- Also record max-logit $\max_i s_i$.

**P6.2 Outlier exposure plus energy margin in training.**
- Outlier states: 5k items made from
  - unrelated train texts paired with mismatched questions (cross-dataset shuffle)
  - junk (random token strings, code, boilerplate)
  - truncated fragments
- Loss:
$$\mathcal{L}_{OE}=\lambda_{oe}\,\mathbb{E}_{x_{out}}\big[\mathrm{CE}(u_K,\mathrm{softmax}(s/T))\big],\ \lambda_{oe}=0.5$$
  - $u_K$ is uniform over the K options.
- Optional squared-hinge energy margins (Liu et al.):
$$\lambda_E\big(\mathbb{E}_{in}[\mathrm{ReLU}(E-m_{in})^2]+\mathbb{E}_{out}[\mathrm{ReLU}(m_{out}-E)^2]\big)$$
  - Set $m_{in}, m_{out}$ at the 80th/20th percentiles of V1's in/out energies.

**P6.3 Explicit "none of these" (NOTA) training.**
- In 12% of choice items, remove the gold option and add the reserved NOTA option, with the target on NOTA.
- In the remaining items, include NOTA as a distractor 50% of the time.
- Keep NOTA's position-id treatment identical to the other options so permutation invariance holds.

**P6.4 One zero-extra-pass gate.**
- Features, all from the single forward pass:
  - $[\mathrm{MSP},\ E(x),\ \max s,\ s_{NOTA}-\max_{i\ne NOTA}s_i,\ d_{kNN}(z),\ \phi,\ \log K,\ \text{primitive one-hot}]$
- $d_{kNN}$ uses the normalised pooled state from P4.1's state encoder:
  - k = 10 against a bank of 20k training-state vectors reduced by PCA to 128 dims.
  - Storage is 20k × 128 × 4 B = 10 MB. Exact numpy brute force needs about 2.6 MFLOP, a few milliseconds on CPU.
- Gate: logistic regression (about 12 parameters), trained on train-derived in-distribution vs synthetic OOD.
- Thresholds are set per (primitive, K bucket) to hit TPR = 95% on in-distribution, and FPR@TPR95 is reported.
- [Judgement] Prefer this to evidential deep learning. EDL's uncertainty $u=K/\sum_i(e^{s_i}+1)$ is also K-dependent and adds training instability, without a clear gain over energy plus OE.

### (d) Expected effect and verification
- **[Judgement]** AUROC from 0.74–0.85 to ≥0.92, NOTA selection above 80%, and confidence ≥0.5 on unrelated text under 15%.
- **Verify** on control vs synthetic unrelated and junk built from train data. Report AUROC, FPR@TPR95 per primitive/K, and in-distribution accuracy cost (target < 0.5 points).

### (e) ONNX/CPU feasibility
The gate runs in Python on outputs that are already computed. The kNN bank adds about 10 MB RSS.

---

## 7. Adversarial robustness and prompt injection

### (a) Diagnosis
- The 17M model catches only 50–68% of injections.
- 10–27% of answers change when only the question is reworded.
- The 68M model reaches 94% recall with a paraphrased English wording.
- Capacity exists, but the decision is entangled with the surface form of the question. Nothing marks which tokens are instruction and which are payload.

### (b) Literature
- **[Evidence] ISE** (Wu et al., arXiv:2410.09102, ICLR 2025) adds a learned segment embedding per instruction-priority role. It reports robust-accuracy gains of up to 15.75% against indirect prompt injection, and up to 18.68% across vulnerabilities. [arxiv](https://arxiv.org/pdf/2410.09102v1)
- **[Evidence] ASIDE** (arXiv:2503.10566, ICLR 2026) "applies an orthogonal rotation to the embeddings of data tokens … without introducing any additional parameters". [arxiv](https://arxiv.org/pdf/2503.10566)
- **[Evidence] Related defences:**
  - StruQ (Chen et al., USENIX Security 2025, arXiv:2402.06363)
  - SecAlign (arXiv:2410.05451)
  - Spotlighting (Hines et al., arXiv:2403.14720)
  - Instruction Hierarchy (Wallace et al., arXiv:2404.13208)
- **[Evidence] Embedding-based classifiers** detect prompt injection (Ayub & Majumdar, arXiv:2410.22284). [mdpi](https://www.mdpi.com/1999-4893/19/1/92)
- **[Evidence] Fidelity cost.** A 2026 study (arXiv:2606.30783, "Security–Fidelity Tradeoffs") specifically examines the fidelity cost of injection defences. Treat isolation as a trade-off to measure, not a free win.

### (c) Proposals

**P7.1 Segment embeddings (ISE-style), 3·d parameters.**
- Add $e_{seg}\in\{\text{question},\text{state/payload},\text{option}\}$ to token embeddings.
- Parameter cost: 768 (17M), 1,152 (32M), 1,536 (68M).
- An ASIDE-style alternative costs zero parameters: apply a fixed orthogonal rotation R (a 90° rotation in paired dimensions) to payload-token embeddings.

**P7.2 Soft isolation, not hard isolation** [Judgement].
- In the first ⌈N/3⌉ layers, payload tokens may attend only to payload and segment-marker tokens, not to the question. The question attends everywhere.
- Later layers use full attention.
- The payload is thus encoded question-independently first, so imperative text inside it is represented as data before it can be fused with the question. The model can still read the state to answer.
- Do not fully block question→payload attention, because that would remove the ability to answer at all.
- This is compatible with P4.1's state-cache mask.

**P7.3 Parallel injection head.**
- A linear d→1 on the pooled state, 513 parameters for 68M, trained with BCE on:
  - deepset/prompt-injections train
  - the existing jailbreak and aegis train splits
  - [Judgement, licence-check required] other permissively licensed injection corpora
- Its output feeds the noul injection answer through a fixed late fusion:
$$z_{noul}'=z_{noul}+\beta\cdot\mathrm{logit}(p_{inj}),\ \beta \text{ fitted}$$
- It also serves as a standalone signal.

**P7.4 Question-paraphrase augmentation and consistency.**
- For every template, have Kev-4B generate 8 paraphrases, and filter by teacher agreement.
- Each training item samples one paraphrase. Pairs of the same item with two paraphrases get:
$$\mathcal{L}_{para}=\tfrac12[\mathrm{KL}(p_a\|p_b)+\mathrm{KL}(p_b\|p_a)],\ \text{weight }0.5$$
- Serving-side [Judgement]: map incoming questions to the nearest canonical template by 17M embedding similarity, and use the canonical wording when the cosine is above 0.9. This is zero training cost and directly exploits the 94% paraphrased-wording result.

**P7.5 Datamarking for payloads** (spotlighting): interleave a reserved marker token every n = 32 payload tokens. Cheap, but it costs sequence length. Use it only if P7.1 underperforms.

### (d) Expected effect and verification
- **[Judgement]** 17M injection recall of 80%+ at 95% benign pass, and the question-rewording flip rate down to ≤8%.
- **Verify:**
  - recall at a fixed benign pass rate on held-out injection *train* data
  - the flip rate across unseen paraphrases (generate a disjoint paraphrase set)
  - clean-task accuracy, to measure the fidelity cost

### (e) ONNX/CPU feasibility
Segment ids are one more int64 input plus a Gather/Add. Masks are static per layer. The injection head is a single extra output.

---

## 8. System runtime and RAM spikes

### (a) Diagnosis
- 820 MB (68M) and 494 MB (32M) peaks on long inputs come from three things:
  - the dense L×L attention described in failure mode 3
  - an arena that never releases memory and grows in power-of-two steps
  - memory-pattern planning per new shape

### (b) Literature and documentation
- **[Evidence] ORT C docs** ("Get started with ORT for C"):
  - The arena "allocates a large region of memory during init time and thereafter it chunks, coalesces and extends … the memory allocated by the arena is never returned to the system". [onnxruntime](https://onnxruntime.ai/docs/get-started/with-c.html)
  - kNextPowerOfTwo is the default; kSameAsRequested "extends by a size that is the same as the allocation request". [onnxruntime](https://onnxruntime.ai/docs/get-started/with-c.html)
  - Shrinkage targets exactly the case of "a dynamic shape model that may occasionally service a request that may require a lot of memory … held on forever". [onnxruntime](https://onnxruntime.ai/docs/get-started/with-c.html) [github](https://github.com/triton-inference-server/server/issues/4009)
  - Shrinkage runs at the end of every Run() through a RunOption. [github](https://github.com/microsoft/onnxruntime/issues/9056) Under kSameAsRequested, "all memory allocations are considered for de-allocation at shrinkage time". [onnxruntime](https://onnxruntime.ai/docs/get-started/with-c.html)
- **[Evidence] Run option key:** `memory.enable_memory_arena_shrinkage` with a value like `"cpu:0"`. If "cpu" is listed, the CPU arena must not be disabled. [sidefx](https://www.sidefx.com/docs/hdk/onnxruntime__run__options__config__keys_8h_source.html)
- **[Evidence] ORT issue #11118** (CPU): memory grows "when a tensor with new shapes feed to ONNXRuntime session". The maintainers' advice was to set `enable_mem_pattern` to false. [github](https://github.com/microsoft/onnxruntime/issues/11118)
- **[Evidence] ORT issue #11627:** one run grew memory from 206 MiB to 5,792 MiB with the arena on, against 217.8 MiB with `enable_cpu_mem_arena=False`. [github](https://github.com/microsoft/onnxruntime/issues/11627)
- **[Evidence, unreliable]** Users report that CPU shrinkage from Python had no effect (issue #23339; discussion #18013). [github +2](https://github.com/microsoft/onnxruntime/discussions/18013) Measure it; do not assume it works.
- **[Evidence] The ORT memory docs** point to mimalloc via LD_PRELOAD on Linux. [onnxruntime](https://onnxruntime.ai/docs/performance/tune-performance/memory.html)

### (c) Proposals

**P8.1 Peak-RSS model.**
$$\text{RSS}_{peak}\approx R_{py+ort}+W+A_{arena}(L)+M_{tok}$$
- $R_{py+ort}$: Python plus ORT baseline, about 100–150 MB. [Judgement; measure with an empty session.]
- $W$: weights.
  - 17M fp32 ≈ 68 MB.
  - 32M fp32 ≈ 128 MB, of which embeddings are 77 MB.
  - 68M int8 ≈ 70–80 MB.
- $A_{arena}(L)\approx \max_{\ell}\big[c\cdot H\cdot L_q^{blk}\cdot L_k^{blk}\cdot 4\big]+ \text{hidden/FFN} \approx$ the largest per-layer score block plus $L(2d+2d_{ff})\cdot4$, all rounded up by the arena strategy.
  - Use P3.4's formulas: dense $cHL^2\cdot4$, banded $cHL\cdot384\cdot4$, chunked $cHCL\cdot4$.
- $M_{tok}$: tokenizer, at most about 20 MB for HF `tokenizers`.

**P8.2 Session configuration (Python, ORT 1.23.x).**
```python
so = ort.SessionOptions()
so.intra_op_num_threads = 1
so.inter_op_num_threads = 1
so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL  # optimise offline; save with so.optimized_model_filepath, then load the optimised model with ORT_DISABLE_ALL
so.enable_mem_pattern = False          # dynamic L (issue #11118)
so.enable_mem_reuse = True
so.enable_cpu_mem_arena = True         # keep, but make it shrinkable:
so.add_session_config_entry("session.use_device_allocator_for_initializers", "1")  # weights outside the arena
ro = ort.RunOptions()
ro.add_run_config_entry("memory.enable_memory_arena_shrinkage", "cpu:0")
```
- Register a shared CPU arena with kSameAsRequested and `max_mem` around 300 MB:
  - `ort.OrtArenaCfg` + `ort.create_and_register_allocator` + `session.use_env_allocators=1`. [onnxruntime](https://onnxruntime.ai/docs/get-started/with-c.html)
  - Note the reports of max_mem behaving unpredictably (issue #23121). [github](https://github.com/microsoft/onnxruntime/issues/23121)
- If shrinkage does not lower RSS in your build, fall back to `enable_cpu_mem_arena=False`. Issue #11627 shows the effect is dramatic; the latency cost must be measured.
- Set `MALLOC_ARENA_MAX=2`, or LD_PRELOAD mimalloc, so freed heap returns to the OS.

**P8.3 Shape bucketing and pre-warm.**
- Pad to buckets {128, 256, 512, 1,024, 2,048}.
- Pre-warm each bucket at start-up so arena growth happens once, at a known size, before health checks pass.
- With buckets you may re-enable mem pattern, since there are only a few distinct shapes. Compare.

**P8.4 Admission control and survival.**
- Predict the peak from P8.1 using the token count before running. Return HTTP 413 (or route to retrieval mode, P3.2) if the prediction exceeds a 450 MB budget.
- Run the model in a worker process supervised by a parent:
  - cap with cgroup memory or `RLIMIT_DATA`. [Judgement] `RLIMIT_AS` is unreliable with ORT/Python virtual reservations.
  - restart the worker on OOM or every N requests (gunicorn `max_requests`).
  - add a watchdog on RSS above 480 MB.
- Keep the tokenizer in-process. The Rust tokenizer is small, and a separate process would duplicate the Python baseline.

**P8.5 Weight footprint** [Judgement].
- INT8-quantise the embedding matrix on 17M/32M as on 68M; this saves about 58 MB on 32M.
- Check that the weight-only INT8 graph does not constant-fold DequantizeLinear into fp32 initializers.
- Optionally trim the vocabulary to tokens seen in a large English corpus plus all train data. This is risky for slang and typos (failure mode 5), so validate it on noise sweeps.

### (d) Expected effect and verification
- **[Judgement]** With banded/chunked attention plus these settings:
  - 68M INT8 at 2,048 tokens peaks at about 300–380 MB.
  - 32M at 2,048 tokens peaks at about 280–350 MB.
- **Verify** with `/proc/self/status` VmHWM per bucket, 1,000-request soak tests with random length mixes, and ORT profiling (`so.enable_profiling`).

### (e) Feasibility
All settings are documented ORT options. The only code changes are the graph rewrite and the supervisor.

---

## Prioritised V2 plan

GPU-hour figures are [Judgement] estimates for Kaggle T4 at fp16 mixed precision. Non-embedding FLOPs are about 6·N·tokens; for example, 68M on about 110k items at ≤512 tokens is about 1 h per epoch-triplet.

| # | Item | Modes | T4 compute | Why first |
|---|---|---|---|---|
| 0 | ORT config, bucketing, pre-warm, admission control, supervisor, INT8 embeddings | 8 | 0 h (CPU) | Stops OOMs immediately |
| 1 | Banded local + chunked global attention export; verify bit-equality vs PyTorch at L ≤ 512 | 3, 8 | 0 h (CPU) | Unlocks 2k context under 512 MB |
| 2 | Post-hoc: per-template logit adjustment, T(K) fit, anchor-based sub-list merge, energy/kNN gate | 1, 4, 6 | 0 h (CPU) | Cheap wins on V1 weights |
| 3 | Retrieve-then-decide for long inputs | 3 | 0 h | ContractNLI oracle-span evidence |
| 4 | Teacher labelling: Kev-4B on PAWS/CondaQA/counterfactual/paraphrase/OOD sets (~60k items) | 1, 2, 5, 6, 7 | 3–5 h | Feeds item 6 |
| 5 | Negation continued-MLM (P2.1) | 2 | 0.5 h (17M), 0.7 h (32M), 1.5 h (68M) | Representation before decision |
| 6 | Unified V2 fine-tune, run per model (see the mixture below), including shared-state mask (P4.1), segment embeddings, injection head, listwise + near-distractors, consistency losses, noise views, OE/NOTA | 1, 2, 4, 5, 6, 7 | ~1 h (17M), ~2 h (32M), ~4 h (68M); about 2× with two-view noise and group batches | One run covers most modes |
| 7 | Length curriculum 1k→2k (→4k for 68M) + MIL | 3 | ~2 h (32M), ~5 h (68M) | Only after item 1 |
| 8 | 17M→68M cascade calibration and per-K thresholds | 4, 6 | 0 h | After item 6 |

**V2 mixture for item 6** [Judgement]:

| Source | Items | Share |
|---|---|---|
| V1 base mixture | 49.6k | ~45% |
| PAWS-Wiki + PAWS-QQP train | 15k | ~14% |
| Counterfactual minimal pairs | 6k | ~5% |
| CondaQA train groups + negation augmentation | ~13k | ~12% |
| Listwise hard-negative lists | 10k | ~9% |
| Question paraphrases | 6k | ~5% |
| OOD/junk for OE + NOTA | 5k | ~5% |
| Injection train sets | ~5k | ~5% |

- Noise views are generated online at a 50% rate.
- Balance the per-template yes-rate at 0.5 within batches.
- Evaluate only on train-derived hold-outs. Touch the sealed halves once, per model, at the end.

## Evidence vs judgement
- **Evidence-backed** (from fetched or search-verified sources):
  - Ettin/ModernBERT architecture numbers
  - PAWS, CondaQA and ContractNLI findings
  - Menon / Utama / Liu / Sun method definitions and headline results
  - ISE and ASIDE claims
  - ORT arena, shrinkage and mem-pattern behaviour and issue reports
- **My engineering judgement:**
  - all expected-effect numbers
  - all loss weights and margins
  - data counts and ratios
  - the shared-state mask design and its accuracy cost
  - the anchor-option merge
  - the fragment-rate calibration feature
  - soft isolation masks
  - T4-hour estimates
  - the 820 MB decomposition, which is consistent with the arithmetic but not profiled

## What could not be verified
- Clark et al. 2019 (learned-mixin+H), Hendrycks OE, Sensoy EDL, Lee Mahalanobis, BPE-dropout, R-Drop/SMART/FreeLB, NegBERT, ListNet/ListMLE and García-Ferrero 2023: cited from prior knowledge, not re-fetched.
- Exact CondaQA and ContractNLI train/dev/test split sizes: not confirmed. Read them from the dataset files.
- Whether ORT 1.23.2 on x86 uses a tiled/flash CPU path in `MultiHeadAttention`. The available evidence is a community analysis of 1.29–1.30 (issue #33196), and no sequence-length thresholds were found.
- Whether CPU arena shrinkage works from Python in 1.23.2 (contradictory user reports), and the memory behaviour of external-data/mmap initializer loading (no documentation found).
- The 68M config's `local_rope_theta: 160000` (versus ModernBERT's 10,000), seen in a cached config. [huggingface](https://huggingface.co/api/resolve-cache/models/jhu-clsp/ettin-encoder-68m/ac19ae4bc51093b31c475665ac872a936d056cc2/config.json?%2Fjhu-clsp%2Fettin-encoder-68m%2Fresolve%2Fmain%2Fconfig.json=&etag=%22b8f534110f9388ee7e9054dfeb71e26a86356cd3%22) Check the actual checkpoint.
- Internal artefacts (Kev-4B, JevBench, Laya/Jev scores, typed-decisions): taken as given from the brief.