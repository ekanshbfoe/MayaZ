# Laya (Convai Innovations) Teardown: Architecture, RLCD Training, and Known Failure Modes

Laya is a fully fine-tuned bidirectional encoder (ModernBERT-large for English, mmBERT-base for multilingual) with a small 2-layer transformer head that scores each answer option at its own `[MASK]` token and softmaxes the scores within each question. [huggingface +3](https://huggingface.co/convaiinnovations/laya) Its "RLCD" training is a REINFORCE estimator layered on a supervised soft cross-entropy objective. [github +2](https://github.com/NandhaKishorM/laya/issues/238) The shipped probabilities are not calibrated until you refit temperatures, [github](https://github.com/NandhaKishorM/laya/blob/main/BENCHMARKS.md) and naive INT8 quantization breaks the model. [github](https://github.com/NandhaKishorM/laya/issues/790) [huggingface](https://huggingface.co/convaiinnovations/laya)

## TL;DR
- **Architecture:** The English model is ModernBERT-large (395M), fully fine-tuned, plus a head of about 25–26M parameters: two pre-norm `TransformerEncoderLayer`s (d=1024, 16 heads, FFN 4096), an option scorer MLP, and an act/escalate MLP. The tensor header counts 421,293,830 parameters. The multilingual model is mmBERT-base (22 layers, 256k vocab) with the same head, 321,908,998 parameters. Each question is a separate row: `[CLS] {type} question: {instructions} [SEP] [MASK] opt0 [MASK] opt1 … [SEP] {state} [SEP]`. Options share a capped budget (`head_max_len` 192 English, 256 for the other two checkpoints), and the state gets what is left of `max_len` (512 / 1024).
- **Training:** RLCD samples zero-sum Gaussian noise on the logits (4 samples per item in the notebook, σ annealed 0.4→0.1), rewards each sample with log + spherical − RPS scoring, and applies REINFORCE with a group-mean baseline, plus soft cross-entropy against gold distributions from a teacher model. Independent ablations (#741, PR #899) found that soft cross-entropy alone matches or beats it (0.790 vs 0.7715 accuracy). The cross-entropy term is itself the log score, a strictly proper rule, so it is unclear the RL term adds any calibration.
- **Hardware and calibration:**
  - **Quantization:** per-channel dynamic INT8 drops agreement with FP32 to 31/96 (32%); per-tensor gets 64/96; FP32 ONNX gets 96/96. The 0.3.23 release changed the default to per-tensor. Weight-only INT8 is the safe path.
  - **Calibration:** checkpoints ship over-confident. Mean ECE is 0.466 (English) and 0.314 (multilingual) as shipped, falling to 0.081 / 0.106 after one temperature per (type, option-count) bucket. The multilingual checkpoint ships with no temperatures, and the English `choice:11+` temperature of 0.1006 is clamped to 0.5 at load.
  - **Plan around:** the `noul` label bias (#156), the dead act head (#185), slot position bias (#131), and the roughly 20-option ceiling.

---

## 1. Architecture

### 1.1 Backbone, verified

| Item | English `convaiinnovations/laya` | Multilingual `laya-multilingual` | Source |
|---|---|---|---|
| Encoder | `answerdotai/ModernBERT-large`, bidirectional, fully fine-tuned | mmBERT-base | HF model card "Architecture"; `rl_agent_config.json` `"encoder"` |
| Encoder params | 395M (card) | 307M (multilingual card) | HF cards |
| Layers / hidden / heads | 28 / 1024 / 16, GeGLU MLP width 2624 | 22 / 768 / 12, MLP width 1152 | rMLX issue #648 (read from tensor header); author Dev.to post |
| Attention | Global on layers 0, 3, 6, …; sliding window 128 on the others; RoPE base 160k global / 10k local | Same pattern; RoPE 160k / 160k | rMLX #648 |
| Vocab | 50,368 | 256,000 (`tokenizer.json` 34 MB) | rMLX #648; GitHub README |
| Total params | 421M (card); 421,293,830 exact (tensor header) | 322M (card); 321,908,998 exact | HF card; rMLX #648 |
| `model.safetensors` | 843 MB on Hub; the card's load comment says "~808 MB" | 644 MB on Hub; card says "~647 MB" | HF file listings; HF card code comments |
| Tensor dtype | F32 + F16 shown on Hub; MLX copy is 206 tensors, all F16, 842,609,225 bytes | F16 | HF page; rMLX #648 |

**Verdict:** All three claims check out:
- ModernBERT-large at 395M, fully fine-tuned, with a 421M total. [huggingface](https://huggingface.co/convaiinnovations/laya) [dev](https://dev.to/aimodels-fyi/a-beginners-guide-to-the-laya-model-by-convaiinnovations-on-huggingface-bg)
- mmBERT-base with 22 layers, a 256k vocab and a 322M total. [huggingface +2](https://huggingface.co/convaiinnovations/laya)

The 808/647 MB vs 843/644 MB gap is most likely MB-vs-MiB rounding or a precision difference. I could not verify which.

### 1.2 Decision head, verified

The tensor names and shapes come from the rMLX #648 header dump. The module descriptions come from the author's Dev.to post and the go-laya port (PR #47).

- **`type_emb`** `[3, 1024]`: a question-type embedding (choice=0, score=1, noul=2), **added to every encoder output position**, not only the CLS token. [github +2](https://github.com/Pushkinist/rMLX/issues/648)
- **`head.layers.{0,1}`**: 2 × `nn.TransformerEncoderLayer`.
  - d=1024, 16 heads (go-laya derives `nhead = max(1, d//64)`), ReLU FFN 1024→4096→1024, LayerNorm with bias, dropout 0.1. [github +3](https://github.com/Pushkinist/rMLX/issues/648)
  - `norm_first=True` (pre-norm) with **no final norm**. This omission is the root cause of #185 (see §3). [github](https://github.com/NandhaKishorM/laya/pull/192) [github](https://github.com/NandhaKishorM/laya/issues/185)
  - A key-padding mask is applied. [github](https://github.com/Pushkinist/rMLX/issues/648) [github](https://github.com/NandhaKishorM/laya/blob/28d43add7e47ce502489c9433310d55276c64e0f/laya/common.py)
  - The Dev.to post sizes this block at **~25.2M**, which matches 2 × (4·1024² attention + 2·1024·4096 FFN) ≈ 25.2M. [dev](https://dev.to/nandakishor_m_6cc0adfde9f/i-built-non-autoregressive-decision-models-a-year-ago-then-a-frontier-lab-called-it-a-18me)
- **Option scorer** (~1.05M): `LayerNorm(1024) → Linear(1024,1024) → GELU → Linear(1024,1)`. It produces one scalar logit per `[MASK]` position, collected with `torch.gather`. [dev](https://dev.to/nandakishor_m_6cc0adfde9f/i-built-non-autoregressive-decision-models-a-year-ago-then-a-frontier-lab-called-it-a-18me) [github](https://github.com/NandhaKishorM/laya/blob/28d43add7e47ce502489c9433310d55276c64e0f/laya/common.py)
- **Act/escalate head** (~0.26M): `Linear(1028,256) → GELU → Linear(256,2)`. [github](https://github.com/Pushkinist/rMLX/issues/648) [dev](https://dev.to/nandakishor_m_6cc0adfde9f/i-built-non-autoregressive-decision-models-a-year-ago-then-a-frontier-lab-called-it-a-18me)
  - Input: the pooled `h[:,0]` (CLS, 1024 dimensions) plus 4 distribution features: top-1 p, the top-1−top-2 margin, normalized entropy, and `k/255`. [dev](https://dev.to/nandakishor_m_6cc0adfde9f/i-built-non-autoregressive-decision-models-a-year-ago-then-a-frontier-lab-called-it-a-18me) [github](https://github.com/NandhaKishorM/laya/blob/28d43add7e47ce502489c9433310d55276c64e0f/laya/common.py)
  - The act hidden size of 256 is hard-coded at `laya/common.py:101` (per go-laya PR #47). [github](https://github.com/MeKo-Christian/go-laya/pull/47)
- **`temperature`** `[3]`: one temperature per question type, stored in the safetensors file. [github](https://github.com/NandhaKishorM/laya/blob/28d43add7e47ce502489c9433310d55276c64e0f/laya/common.py) The `temperature_by_options` buckets live in `rl_agent_config.json`. [github](https://github.com/Pushkinist/rMLX/issues/648)
- **How backbone and head combine:**
  1. Encoder hidden states [L × d].
  2. Add `type_emb[qtype]`.
  3. Run the 2-layer head transformer.
  4. Gather at the marker positions, then score.
  5. Compute `softmax(z / T)` over that question's valid options; masked slots are filled with −1e4. [github +2](https://github.com/Pushkinist/rMLX/issues/648)
- **Sum check:** 395M + 25.2M + 1.05M + 0.26M ≈ 421.5M, consistent with the 421,293,830 header count.

### 1.3 Sequence layout (no text generation)

Sources: `laya/common.py` `build_sequence` / `render_options` as described in rMLX #648 and the OpenJevSwift #58 port; Dev.to §3.

```
[CLS] "{type} question: {instructions}" [SEP] [MASK] opt0 [MASK] opt1 … [SEP] {state tokens} [SEP]
```
- **Option rendering:**
  - choice: `key`, or `key: description`. [github](https://github.com/Pushkinist/rMLX/issues/648) [github](https://github.com/NandhaKishorM/laya/blob/28d43add7e47ce502489c9433310d55276c64e0f/laya/common.py)
  - score: `level {i}: {text}`. [github](https://github.com/Pushkinist/rMLX/issues/648) [github](https://github.com/NandhaKishorM/laya/blob/28d43add7e47ce502489c9433310d55276c64e0f/laya/common.py)
  - noul: `false: {desc}` / `true: {desc}`. The defaults are "no, the statement does not hold" / "yes, the statement holds". [github](https://github.com/NandhaKishorM/laya/blob/28d43add7e47ce502489c9433310d55276c64e0f/laya/common.py) Since #163 an optional `labels` map can override the model-facing words; it must contain exactly the `false` and `true` keys. [github +2](https://github.com/Pushkinist/rMLX/issues/648)
- **Truncation rules:**
  - Each option text is capped at 48 tokens. [github +2](https://github.com/Algorythm-Canada/OpenJevSwift/issues/58)
  - The instruction is cut to no fewer than 8 tokens. [github](https://github.com/Algorythm-Canada/OpenJevSwift/issues/58) [github](https://github.com/NandhaKishorM/laya/blob/28d43add7e47ce502489c9433310d55276c64e0f/laya/common.py)
  - Literal `[MASK]` characters in user input are replaced by spaces. [github](https://github.com/Algorythm-Canada/OpenJevSwift/issues/58) [github](https://github.com/NandhaKishorM/laya/blob/28d43add7e47ce502489c9433310d55276c64e0f/laya/common.py)
  - The state is right-truncated to fit `max_len`. [github](https://github.com/Algorythm-Canada/OpenJevSwift/issues/58) [github](https://github.com/NandhaKishorM/laya/blob/28d43add7e47ce502489c9433310d55276c64e0f/laya/common.py)
  - A JSON state is serialised as `json.dumps(ensure_ascii=False)` (receptron/laya port). [github](https://github.com/receptron/laya) [github](https://github.com/NandhaKishorM/laya/blob/28d43add7e47ce502489c9433310d55276c64e0f/laya/common.py)
- **Multiple questions:** each question is **its own row**. All rows for a call are collated into one batch and one forward pass, and the state is re-encoded in every row. [dev](https://dev.to/nandakishor_m_6cc0adfde9f/i-built-non-autoregressive-decision-models-a-year-ago-then-a-frontier-lab-called-it-a-18me) There is no shared-state block attention across questions. As a result, cost grows with question count: English on a T4 takes 39.5 ms for 1 question, 84.5 ms for 5, 158.6 ms for 10 and 771 ms for 50. [huggingface](https://huggingface.co/convaiinnovations/laya) [github](https://github.com/NandhaKishorM/laya) `predict_batch` packs many states × questions per pass. [huggingface](https://huggingface.co/convaiinnovations/laya-typed-decisions) [github](https://github.com/NandhaKishorM/laya)
- **Readout:**
  - `choice` = argmax label. [github](https://github.com/NandhaKishorM/laya)
  - `score` = **expected ordinal level** Σ i·P(level i). [github](https://github.com/Pushkinist/rMLX/issues/648) [github](https://github.com/NandhaKishorM/laya)
  - `noul` = P(second slot, "true"). [github](https://github.com/Pushkinist/rMLX/issues/648) [github](https://github.com/NandhaKishorM/laya)
  - `confidence` = **1 − H(p)/log K**. This is *not* calibrated (`laya/common.py` docstring cited in PR #685), and it is not Jev's `(n·p_max−1)/(n−1)`. [github +3](https://github.com/NandhaKishorM/laya/blob/main/README.md)
  - `answer_confidence` = **max p**, the quantity temperature scaling targets. The `min_confidence` abstention gate reads it. [github +2](https://github.com/NandhaKishorM/laya/blob/main/README.md)
- **Temperature lookup:** `T = temperature_by_options["{type}:{2|3-5|6-10|11+}"]` if the bucket exists, else `temperature[type]`. [github](https://github.com/Pushkinist/rMLX/issues/648) [github](https://github.com/NandhaKishorM/laya/blob/28d43add7e47ce502489c9433310d55276c64e0f/laya/common.py)

### 1.4 Option order and position bias

- **`option_order` semantics:** a permutation where slot `s` shows option `option_order[s]`. Probabilities are always un-permuted back to the caller's key order, so the field only changes presentation (GitHub README "Option order"). [github](https://github.com/NandhaKishorM/laya/tree/6d942c92081fbc139e736bbd9ac0023223c29b7f) [github](https://github.com/NandhaKishorM/laya)
- **Measured bias:** `research/eval/presentation_checks.py` places five options with *identical text* on the English checkpoint. The per-slot logits centre at **[+1.68, +1.47, +0.11, −1.35, −1.91]**, a 3.59-logit spread driven by position alone (`tests/test_option_order.py`, PR #951). [github](https://github.com/NandhaKishorM/laya) [github](https://github.com/NandhaKishorM/laya/pull/951)
- **Multilingual first-slot deficit (#131):** `laya-multilingual` almost never picks the first-listed score level, in Japanese or English (0/290 English). [github +2](https://github.com/NandhaKishorM/laya/pull/951)
  - "Not urgent" was chosen 0 times when listed first and 285 times when listed last. [github](https://github.com/NandhaKishorM/laya/issues/131)
  - The `level N:` prefix is the main culprit: slot 0 sits 3.4 (ja) / 5.2 (en) logits below the other slots with the prefix, against 0.4 / 0.06 without it. [github](https://github.com/NandhaKishorM/laya/issues/131)
  - The maintainer's ruling is that the bias lives in the weights and needs a retrain. [dev](https://dev.to/genelab_999/i-didnt-fix-the-bug-contributing-to-a-20k-star-ml-repo-by-measuring-it-1lg7) [github](https://github.com/NandhaKishorM/laya/issues/131)
  - The gate in PR #259 measured slot-0 logits of English +0.664 (PASS) and multilingual −0.492 (FAIL), against a threshold of ≥ −0.20. [dev](https://dev.to/genelab_999/i-didnt-fix-the-bug-contributing-to-a-20k-star-ml-repo-by-measuring-it-1lg7)
- **Order instability on permutation** (BENCHMARKS.md), against Jev's 0.13: [github](https://github.com/NandhaKishorM/laya/blob/main/BENCHMARKS.md)

  | Suite | English | Multilingual |
  |---|---|---|
  | massive_intent.en (20 options) | 0.150 | 0.230 |
  | en.emotion | 0.040 | 0.090 |
  | xnli.en | 0.000 | 0.015 |

- **Structural fix (PR #951):** an opt-in `option_layout: "parallel"`. [github](https://github.com/NandhaKishorM/laya/blob/main/README.md)
  - Every option starts at the same position id and cannot attend to any other option. [github](https://github.com/NandhaKishorM/laya/pull/951)
  - ModernBERT's sliding window is measured in position ids. [github](https://github.com/NandhaKishorM/laya/pull/951)
  - Because the head has no positional encoding, a permutation can then only permute the logits; this was tested across all 24 orders of 4 options with max diff < 1e-5. [github](https://github.com/NandhaKishorM/laya/pull/951)
  - The maintainer says (PR #1035) it shipped in 0.3.29. [github](https://github.com/NandhaKishorM/laya/pull/1035)
  - Caveat: label *text* still matters. [github](https://github.com/NandhaKishorM/laya/pull/951)
- **Training gap:** options are never shuffled in the shipped training scripts (#887). [github](https://github.com/NandhaKishorM/laya/issues/887) This contradicts the Dev.to claim that the pipeline "dynamically shuffles option orders". [github](https://github.com/NandhaKishorM/laya/issues/887) [dev](https://dev.to/nandakishor_m_6cc0adfde9f/i-built-non-autoregressive-decision-models-a-year-ago-then-a-frontier-lab-called-it-a-18me)

---

## 2. Training pipeline (RLCD)

### 2.1 What is in the repo

- **`rl_agent_config.json`** (English root, 745 B): [huggingface](https://huggingface.co/convaiinnovations/laya/tree/main)
  - `encoder: answerdotai/ModernBERT-large`, `head_layers: 2`, `max_len: 512`, `head_max_len: 192`, `max_prefixes: 6`. [huggingface](https://huggingface.co/convaiinnovations/laya/blob/main/rl_agent_config.json)
  - `act_costs: {escalate: 0.5}`, `cost_wrong_act: 3.0`, `amp_dtype: bf16`. [huggingface](https://huggingface.co/convaiinnovations/laya/blob/main/rl_agent_config.json)
  - `temperature: [1.6369, 1.2514, 1.9834]` (choice / score / noul). [huggingface](https://huggingface.co/convaiinnovations/laya/blob/main/rl_agent_config.json)
  - `temperature_by_options`: `choice:2` 1.9064, `choice:3-5` 1.7602, `choice:6-10` 1.0000, `choice:11+` **0.1006**, `score:3-5` 1.2514, `noul:2` 1.9834. [huggingface](https://huggingface.co/convaiinnovations/laya/blob/main/rl_agent_config.json)
  - `training: {updates: 7313, epochs_completed: 1, hours: 1.96, world_size: 1, fine_tuned_from_checkpoint: true}`. [huggingface](https://huggingface.co/convaiinnovations/laya/blob/main/rl_agent_config.json)
  - The training block indicates the released English weights came from a 1-epoch continuation run on top of an earlier checkpoint. The earlier stages are not documented.
- **Multilingual `rl_agent_config.json`** (472 B): temperatures `[1.0, 1.0, 1.0]` and no buckets, so it is uncalibrated (rMLX #648). [github +2](https://github.com/Pushkinist/rMLX/issues/648)
- **Hub repo files:** `rl_common.py` (19.1 kB), `rl_agent_api.py` (4.73 kB) and `email_utils.py` are the original release code. [huggingface](https://huggingface.co/convaiinnovations/laya/tree/main) `rl_agent_api.py` applies `z = logits / temp` (vllm.cpp PR #3263). [huggingface](https://huggingface.co/convaiinnovations/laya/tree/main) [github](https://github.com/mudler/vllm.cpp/pull/3263)
- **Training-loop copies:** [github](https://github.com/NandhaKishorM/laya/issues/887)
  - Kaggle DDP notebook: `notebooks/laya_finetune_typed_decisions_2xT4_kaggle.ipynb`. [github](https://github.com/NandhaKishorM/laya/issues/887)
  - Apple-Silicon script: `notebooks/laya_finetune_typed_decisions_mps.py`. [github](https://github.com/NandhaKishorM/laya/issues/887)
  - `research/scripts/finetune_single_device.py`. [github](https://github.com/NandhaKishorM/laya/issues/887)
  - Shared primitives (`laya.train.rlcd_loss`, `sigma_at`, `items_from_rows`, `split_calibration`, plus `laya.calibrate.fit_temperature_map`) were adopted by PR #1017 and are proposed in PR #899 (still open). [github +2](https://github.com/NandhaKishorM/laya/pull/1017)

### 2.2 Reward: verbatim `proper_reward` (`laya/common.py` @ 28d43add)

```python
def proper_reward(q, target, qtype, mask, w_sph=0.5, w_rps=1.0, log_floor=-9.21):
    q = q * mask
    logq = torch.log(q.clamp_min(1e-12)).clamp_min(log_floor)
    log_score = (target * logq).sum(-1)
    sph = (target * q).sum(-1) / q.norm(dim=-1).clamp_min(1e-9)
    r = log_score + w_sph * sph
    if score-type: rps = Σ((cumsum(q) − cumsum(target))² · mask) / (k − 1);  r -= w_rps * rps
    return r
```
- **Formula:** R(q,y) = S_log + w_sph·S_sph − w_rps·S_RPS, where the RPS term applies **only to `score` questions**. [github](https://github.com/jsboige/CoursIA/issues/17878) [github](https://github.com/NandhaKishorM/laya/blob/28d43add7e47ce502489c9433310d55276c64e0f/laya/common.py)
- **Weights:** the code defaults are w_sph = 0.5 and w_rps = 1.0, [github](https://github.com/NandhaKishorM/laya/blob/28d43add7e47ce502489c9433310d55276c64e0f/laya/common.py) which match the Dev.to formula `S_log + 0.5·S_sph − 1.0·S_rps`. [dev](https://dev.to/nandakishor_m_6cc0adfde9f/i-built-non-autoregressive-decision-models-a-year-ago-then-a-frontier-lab-called-it-a-18me) The notebook appears to call it with **w_sph = 0.75**, based on:
  - a snippet quoted in #238; [github](https://github.com/NandhaKishorM/laya/issues/238)
  - the third-party `Snugasabug/laya-finetuned-rlcd` card ("spherical 0.75, ranked-probability 1.0");
  - the third-party `shanaka95/laya-fintiment` card ("w_sph=0.75 … REINFORCE with group-mean baseline, group_size=4").
  
  **Unverified against the notebook source.**
- **Log floor:** −9.21 ≈ ln(1e-4). [dev](https://dev.to/nandakishor_m_6cc0adfde9f/i-built-non-autoregressive-decision-models-a-year-ago-then-a-frontier-lab-called-it-a-18me) [github](https://github.com/NandhaKishorM/laya/blob/28d43add7e47ce502489c9433310d55276c64e0f/laya/common.py)

**Why it forces honest probabilities.** A scoring rule S is *strictly proper* if, for any true distribution p, the expected score E_{y∼p}[S(q,y)] is maximised uniquely at q = p. [dev](https://dev.to/nandakishor_m_6cc0adfde9f/i-built-non-autoregressive-decision-models-a-year-ago-then-a-frontier-lab-called-it-a-18me)
- **Log score:** E[log q_y] = −H(p) − KL(p‖q), maximised only when KL = 0.
- **Spherical score:** E = ⟨p,q⟩/‖q‖, maximised by Cauchy–Schwarz only when q ∝ p.
- **RPS:** the expected squared CDF distance is minimised only at CDF_q = CDF_p.
- **Composites:** any positive combination of strictly proper rules is strictly proper.
- **Contrast with 0/1 reward:** E[R] = Σp_k q_k is linear in q, so it is maximised by putting all mass on the argmax. That is the overconfidence trap the Dev.to post describes. [dev](https://dev.to/nandakishor_m_6cc0adfde9f/i-built-non-autoregressive-decision-models-a-year-ago-then-a-frontier-lab-called-it-a-18me)

The Dev.to post's other claim, that cross-entropy "can only be minimized when the winner logit approaches infinity", holds only for **one-hot** targets. With soft gold targets, as in Laya, soft cross-entropy *is* the expected log score and has the same optimum q = target (#741). [github +2](https://github.com/NandhaKishorM/laya/issues/741)

### 2.3 Policy-gradient update

These details are reported in #238, #741 and PR #899. The verbatim `rlcd_loss` / `sigma_at` source was **not retrieved**.

1. **Exploration noise:** draw `eps = randn((G,) + logits.shape) * sigma * mask`, then make it zero-sum over the valid options with `eps − Σeps/k`. [github](https://github.com/NandhaKishorM/laya/issues/238) A constant shift cancels in softmax, so only zero-sum noise matters. [dev](https://dev.to/nandakishor_m_6cc0adfde9f/i-built-non-autoregressive-decision-models-a-year-ago-then-a-frontier-lab-called-it-a-18me)
2. **Detach:** `z = logits.detach() + eps`. The reward is computed under `no_grad` on `q = softmax(z)`. [github +2](https://github.com/NandhaKishorM/laya/issues/238)
3. **Advantage:** a group-mean baseline over the **G = 4** samples, which includes each sample's own reward, followed by **batch-wide normalisation**. [github](https://github.com/NandhaKishorM/laya/issues/238)
4. **Policy gradient:** the Gaussian log-prob score-function term, an ES-style estimate ≈ E[ε·(r − r̄)]/σ². [github](https://github.com/NandhaKishorM/laya/issues/741)
5. **Total loss:** **`loss_rl + 1.0 · soft-CE`** against the teacher's gold distributions. [github](https://github.com/NandhaKishorM/laya/issues/741) [huggingface](https://huggingface.co/convaiinnovations/laya-typed-decisions)

| Hyperparameter (Kaggle notebook, per #741 "faithful to the notebook" and PR #899) | Value |
|---|---|
| Noise samples per item (G) | 4 |
| σ schedule | 0.4 → 0.1, stepped per epoch |
| Epochs | 4 |
| Effective batch | 64 (`micro_batch=8 × grad_accum=8`) |
| LR | encoder 2.5e-5, head 1e-4; cosine schedule; grad clip 1.0 |
| Precision / lengths | fp16 autocast, gradient checkpointing, `max_len` 1024, `head_max_len` 256 |
| Calibration holdout | seed 20260922, `min(400, len//10)`, held out before sharding (after PR #191) |
| Wall clock | about 4–5 h on Kaggle 2×T4 (typed-decisions card); about 45 min per run on one T4 (PR #899) |

- **Where the Dev.to post disagrees with the repo:** the post gives G = 8, σ 1.0 → 0.3, a per-group z-scored advantage `(r−mean)/(std+1e-6)`, and "zero supervised cross-entropy loss". [dev](https://dev.to/nandakishor_m_6cc0adfde9f/i-built-non-autoregressive-decision-models-a-year-ago-then-a-frontier-lab-called-it-a-18me) [dev](https://dev.to/nandakishor_m_6cc0adfde9f/i-built-non-autoregressive-decision-models-a-year-ago-then-a-frontier-lab-called-it-a-18me) The repo uses G = 4, σ 0.4 → 0.1 and soft-CE at weight 1.0. [github](https://github.com/NandhaKishorM/laya/issues/741) Treat the post as describing an earlier recipe or a simplification; the code-level reports take precedence.
- **Act head training:**
  - Cost matrix: +1 for a correct act, −3 for a wrong act, −0.5 for escalate. Acting therefore pays only when P(correct) > 2.5/4 = 0.625 (Dev.to; matches `cost_wrong_act` 3.0 and `act_costs.escalate` 0.5 in the config). [huggingface](https://huggingface.co/convaiinnovations/laya/blob/main/rl_agent_config.json) [dev](https://dev.to/nandakishor_m_6cc0adfde9f/i-built-non-autoregressive-decision-models-a-year-ago-then-a-frontier-lab-called-it-a-18me)
  - The LAVOIR paper (arXiv 2609.30706, as relayed by the sub-research) says the notebook trains the act head with a **zero-weighted** loss. [arxiv](https://arxiv.org/html/2609.30706v1) **Unverified.**
- **Multi-turn:** conversations are sliced into prefixes (`max_prefixes: 6`). The target is TD(λ=1.0): G_T = y and G_t = (1−λ)V(s_{t+1}) + λG_{t+1}, which with λ = 1 reduces to the Monte-Carlo terminal outcome (HF card; Dev.to §5). [huggingface +3](https://huggingface.co/convaiinnovations/laya)

### 2.4 Does the RL term earn its keep? The evidence says no

**#741** (A100, seed 42, notebook hyperparameters, 1,200 test decisions):

| Objective | Hard accuracy | ECE | Brier |
|---|---|---|---|
| Soft-CE only | **80.50%** | 11.82% | **0.0501** |
| Notebook RLCD | 79.08% | **11.18%** | 0.0543 |
| Directly differentiated proper reward | 79.92% | 12.04% | 0.0516 |

**PR #899** (2,000 decisions):

| Objective | Accuracy | ECE |
|---|---|---|
| `rlcd` | 0.7715 (published: 0.766) | 0.150 |
| `soft-ce` | **0.790** (+0.0185, 95% CI [+0.0035, +0.034]) | 0.157 |

- **#238:** because every item carries a gold distribution and the reward is differentiable, this is "supervised fine-tuning using a policy-gradient estimator", not an RL problem. [github](https://github.com/NandhaKishorM/laya/issues/238) The maintainer agreed and kept the recipe, with the docs now naming the target explicitly. [github](https://github.com/NandhaKishorM/laya/issues/238)
- **Builder takeaway:** use soft cross-entropy, or the directly differentiated proper score, plus post-hoc temperature fitting. Reserve REINFORCE for rewards that are genuinely non-differentiable, such as downstream action costs. [github](https://github.com/NandhaKishorM/laya/issues/741)

### 2.5 Training data

- **typed-decisions checkpoint:**
  - Fine-tuned from `laya` on the `LocalLLaMA/typed-decisions` train split: 1,200 cases, 6,000 decisions. [huggingface](https://huggingface.co/convaiinnovations/laya-typed-decisions) [huggingface](https://huggingface.co/convaiinnovations/laya-typed-decisions)
  - Evaluated on the 400-case / 2,000-decision test split. [huggingface](https://huggingface.co/convaiinnovations/laya-typed-decisions) [daily](https://daily.dev/posts/what-is-laya--ad3lt99k7)
  - The data is **synthetic**. Gold is "the mean of three samples from a teacher of roughly 4B-class capability" (dataset card). [huggingface](https://huggingface.co/convaiinnovations/laya-typed-decisions) [huggingface](https://huggingface.co/datasets/LocalLLaMA/typed-decisions) The specific teacher model is **not named in any primary source I found.**
- **The 0.735 "teacher self-agreement ceiling":**
  - Definition (dataset card): accuracy of a fresh teacher sample against gold built from the other samples. [huggingface](https://huggingface.co/datasets/LocalLLaMA/typed-decisions)
  - The dataset card warns that "scores well above 0.735 mean a model is learning the teacher's quirks". [huggingface](https://huggingface.co/datasets/LocalLLaMA/typed-decisions)
  - Laya's 0.766 and the community fine-tunes reported on their HF cards, from akshatbindal/laya-typed-decisions at 0.757 to agk4444/laya-typed-decisions at 0.789, all exceed it. Read that as a fit to teacher idiosyncrasies, not super-teacher correctness. [huggingface](https://huggingface.co/datasets/Luni/laya-jev-benchmark)
- **Base `laya` training mix** (BENCHMARKS.md / README):
  - In the mix: AG News (0.947), BoolQ (0.830), email spam, phishing, RAG passage relevance, and support triage. [github](https://github.com/NandhaKishorM/laya/blob/main/README.md) [github](https://github.com/NandhaKishorM/laya/blob/main/BENCHMARKS.md)
  - Held out: DAIR Emotion (0.573), deepset prompt-injections (0.698, n=116), SST-5 (0.372), toxic-chat moderation (0.530, macro-F1 0.400), jailbreak guardrails (0.708), and model routing (0.639). [github +2](https://github.com/NandhaKishorM/laya/blob/main/README.md)
  - The Dev.to post claims "100% human-labeled, real-world public datasets" but does not list them. [dev](https://dev.to/nandakishor_m_6cc0adfde9f/i-built-non-autoregressive-decision-models-a-year-ago-then-a-frontier-lab-called-it-a-18me) **The full source list is unverified.**

---

## 3. Known limits and hardware friction

### 3.1 Token budgets

| Checkpoint | `max_len` | `head_max_len` (cap) | Source |
|---|---|---|---|
| `laya` | 512 | 192 | `rl_agent_config.json` |
| `laya-multilingual` | 1024 (encoder up to 8,192 with `max_len=8192`) | 256 | HF card; README |
| `laya-typed-decisions` | 1024 | 256 | typed-decisions card |

- **The cap is not the actual head length.**
  - The renderer uses only as much of the cap as the question needs. `build_sequence` then gives the state `max_len − head_len − 1`. [github +2](https://github.com/NandhaKishorM/laya)
  - On English, the README's department question renders a 48-token head, leaving 463 state tokens, not the card's "~320". [github](https://github.com/NandhaKishorM/laya/tree/6d942c92081fbc139e736bbd9ac0023223c29b7f)
  - Two options leave **483** state tokens; 100 options leave **100**. `predict_long` windows are capped at that room (0.3.23). [github](https://github.com/NandhaKishorM/laya)
  - On multilingual, a 45-token head leaves 978 tokens, not ~768. [github](https://github.com/NandhaKishorM/laya)
- **Per-option allocation:** `per = max(4, (head_max_len − 16) // k)`, with a floor of 8 for `head_ids`. [github](https://github.com/NandhaKishorM/laya) [github](https://github.com/NandhaKishorM/laya/blob/28d43add7e47ce502489c9433310d55276c64e0f/laya/common.py)
  - Past roughly `head_max_len/4` options, the head grows **beyond** the cap and squeezes the state. [github](https://github.com/NandhaKishorM/laya)
  - The card's Banking77 formula `(256 − 16) // 77` gives 3 tokens, while the code floor gives 4. [huggingface](https://huggingface.co/convaiinnovations/laya) [github](https://github.com/NandhaKishorM/laya)
  - The card also attributes the 256-token budget to the English checkpoint, whose cap is actually 192. That is an internal inconsistency. BENCHMARKS.md says "roughly 4 tokens each". [huggingface +2](https://huggingface.co/convaiinnovations/laya)
- **Consequences:**
  - Banking77 scores 0.425 on both checkpoints, against Jev's 0.870 on 72 labels; the identical score points to a budget ceiling. [github](https://github.com/NandhaKishorM/laya/blob/main/BENCHMARKS.md) [github](https://github.com/NandhaKishorM/laya/blob/main/BENCHMARKS.md)
  - On MASSIVE with 58 labels, raising `head_max_len` from 192 to 384 lifts accuracy from 24/58 to 34/58 at about 1.4× CPU time. [github](https://github.com/NandhaKishorM/laya) Option-span collapse caps that question at 43/58 (#543). [github](https://github.com/NandhaKishorM/laya/issues/543)
- **Guards:**
  - `laya.serve` enforces `MAX_CHOICE_OPTIONS = 100` (HTTP 413 before inference). [github](https://github.com/NandhaKishorM/laya)
  - Questions whose options no longer fit at all get 422. [github](https://github.com/NandhaKishorM/laya)
  - The batch endpoint is capped at 64 states. [github](https://github.com/NandhaKishorM/laya)
  - `LAYA_MAX_TOKEN_BUDGET` caps per-request `max_len` / `head_max_len`. [github](https://github.com/NandhaKishorM/laya)
- **Workarounds:**
  - Raise `agent.cfg["head_max_len"]=512` with `max_len=1024`. [huggingface](https://huggingface.co/convaiinnovations/laya)
  - Use `predict_shortlist` or `predict_tournament` to narrow candidates; a narrowed question now drops its stale `option_order` with a warning (#1063). [github](https://github.com/NandhaKishorM/laya/pull/1063)
  - Use a two-step coarse-to-fine hierarchical choice. [huggingface](https://huggingface.co/convaiinnovations/laya)
  - Keep questions under about 20 options. [github](https://github.com/NandhaKishorM/laya/blob/main/BENCHMARKS.md) [github](https://github.com/NandhaKishorM/laya/blob/main/BENCHMARKS.md)
- **Long documents:** with `max_len=8192`, multilingual answered 16–18/20 correctly up to about 4,000 tokens and 8–17/20 beyond. A 4,000-token input takes about 1.7 s on an Apple GPU (`research/scripts/bench_long_context.py`). [huggingface](https://huggingface.co/convaiinnovations/laya) [github](https://github.com/NandhaKishorM/laya)

### 3.2 INT8 quantization: issue #790, fixed by PR #792

Setup: CPU, torch 2.14.1, onnxruntime 1.30.0, dynamo exporter, opset 18. English results over 96 choice decisions (2/3/6/12 options):

| Variant | Agreement with eager | Max prob drift |
|---|---|---|
| ONNX fp32 | **96/96 (100%)** | 0.000 |
| Dynamic per-channel (old default) | **31/96 (32%)** | 0.92 |
| Dynamic per-tensor | 64/96 (67%) | 1.00 |
| Static QDQ MinMax per-tensor | 43/96 (45%) | 0.92 |
| Static QDQ MinMax per-channel | 30/96 (31%) | 0.93 |
| Static QDQ Percentile / Entropy | fails at inference | — |

- **Multilingual (48 decisions):** fp32 100%, per-tensor **83%**, per-channel **40%**. [github](https://github.com/NandhaKishorM/laya/issues/790)
- **Collapse symptom:** a clear checkout-500 ticket came back as billing 0.332 / bug 0.336 / account 0.332. [github](https://github.com/NandhaKishorM/laya/issues/790)
- **Head exclusion does not help:** keeping the head in fp32 via `nodes_to_exclude` gave 67%→66% and 32%→25%. The damage is in the encoder's activation outliers. [github](https://github.com/NandhaKishorM/laya/issues/790)
- **Root cause (as stated in #790):** per-channel weight scales combine incorrectly with per-tensor dynamic activation scales in the `MatMulInteger` rescale. [github](https://github.com/NandhaKishorM/laya/issues/790)
- **Conclusion in #790:** accuracy-safe INT8 "would need QAT or SmoothQuant-style outlier handling". [github](https://github.com/NandhaKishorM/laya/issues/790)
- **Speed and size:** INT8 is about 2× faster than eager and **1.8× faster than fp32** on CPU. Files are 2.8× smaller for ModernBERT-large and 1.4× for mmBERT, whose large embedding stays fp32. There is no INT8 MatMul kernel on the ORT CUDA provider (PR #498). [github](https://github.com/NandhaKishorM/laya/pull/498) [github](https://github.com/NandhaKishorM/laya/issues/790)
- **History:**
  - PR #498 originally shipped per-channel, claiming per-tensor "flipped 3 of 20" and per-channel "flipped none". #790 overturned that. [github](https://github.com/NandhaKishorM/laya/pull/498) [github](https://github.com/NandhaKishorM/laya/pull/792)
  - **0.3.23** made `--quantize` default to per-tensor and added a `--per-channel` opt-in. [github +2](https://github.com/NandhaKishorM/laya/issues/790)
- **Corroboration:**
  - The third-party `nvkudva/laya-web-q8` found dynamic INT8 at 65–77% agreement, but **weight-only INT8 at 100% (26/26), max Δp 0.0158**. [huggingface](https://huggingface.co/nvkudva/laya-web-q8)
  - In-process `torch.ao` `quantize_dynamic` crashes with SIGILL on non-AVX2 CPUs under fbgemm. Under qnnpack it can run *slower* than fp32 (#1065, PR #1067). [github](https://github.com/NandhaKishorM/laya/issues/1065) [github](https://github.com/NandhaKishorM/laya/pull/1067)
- **For your build:** weight-only INT8 (W8A16) or SmoothQuant. Do not use W8A8 dynamic. [huggingface](https://huggingface.co/nvkudva/laya-web-q8) [dev](https://dev.to/ji_ai/activation-outliers-why-w8a8-int8-quantization-wrecks-accuracy-3op6)

### 3.3 Calibration: why it ships over-confident

- **Headline numbers** (BENCHMARKS.md "Calibration"):
  - As shipped, mean ECE is **0.466** (laya) and **0.314** (multilingual). [github](https://github.com/NandhaKishorM/laya/blob/main/BENCHMARKS.md)
  - Refitting one temperature per (type, option count) on held-out data brings this to **0.081** / **0.106**. [github](https://github.com/NandhaKishorM/laya)
  - `laya-multilingual` ships **no fitted temperatures** ([1,1,1]). [github +3](https://github.com/Pushkinist/rMLX/issues/648)
- **Load-time clamp:** temperatures are clamped to **[0.5, 5.0]** at load; [github](https://github.com/NandhaKishorM/laya/issues/637) [github](https://github.com/NandhaKishorM/laya/pull/19) invalid entries fall back to 1.0 and a warning is raised (since 0.3.5). [github](https://github.com/NandhaKishorM/laya/blob/main/README.md) [pypi](https://pypi.org/project/laya-mlx/)
  - The English `choice:11+` = 0.1006 would sharpen logits about 10× and report "a coin flip as near-certainty"; [github](https://github.com/NandhaKishorM/laya/pull/191) it is served as 0.5. [pypi](https://pypi.org/project/laya-mlx/) [github](https://github.com/NandhaKishorM/laya/pull/1039)
  - The notebook's `fit_one_temp` originally clamped to [0.1, 10.0], so fitted values such as 9.886 were silently served as 5.0 (#637, fixed in PR #642). [github](https://github.com/NandhaKishorM/laya/issues/637) [github](https://github.com/NandhaKishorM/laya/pull/885)
- **Khmer:** the English checkpoint scores **0.000 accuracy at 0.952 confidence** with raw temperatures, [github](https://github.com/NandhaKishorM/laya/blob/main/BENCHMARKS.md) and **0.705** confidence as served after the clamp. Its mean confidence never drops below 0.885 at any accuracy level, so script-based routing must happen before the forward pass. [github +2](https://github.com/NandhaKishorM/laya/blob/main/BENCHMARKS.md) Across 51 languages its macro ECE is 0.733 (0.571 as served). [github](https://github.com/NandhaKishorM/laya/blob/main/README.md)
- **"Raw ECE 0.213 vs Jev 0.144":** the HF card says this is the "base checkpoint", but in every table 0.213 is the **typed-decisions** checkpoint's ECE. The base `laya` row shows 0.175. [huggingface +2](https://huggingface.co/convaiinnovations/laya) The typed-decisions card attributes its 0.213 to two causes:
  - It inherited `temperature_by_options` from the base checkpoint, which overrides its own per-type temperatures. [huggingface](https://huggingface.co/convaiinnovations/laya-typed-decisions)
  - Its per-type temperatures `[1.0148, 1.0374, 1.0575]` were fitted **on training data** (#186). [huggingface](https://huggingface.co/convaiinnovations/laya-typed-decisions) A holdout was added in PR #191. [github](https://github.com/NandhaKishorM/laya/pull/191)
- **Why RLCD alone does not deliver calibration:**
  1. Proper scoring rules only guarantee honesty **in expectation on the training distribution**. Deployment states, option counts and languages shift that distribution (Khmer; #394).
  2. Calibration was historically fitted on training items (#186). [huggingface](https://huggingface.co/convaiinnovations/laya-typed-decisions) [github](https://github.com/NandhaKishorM/laya/pull/191)
  3. The clamp overrides fitted values (#637). [github](https://github.com/NandhaKishorM/laya/issues/637)
  4. Mixed precision moves probabilities: bf16 autocast shifts them by up to **0.073** against fp32 and flips 3 of 864 argmaxes, while fp16 stays within 0.019 (`benchmarks/parity_fast.py`, 60 states, RTX 2000 Ada). `LAYA_CUDA_AMP=fp16` selects fp16. [github](https://github.com/NandhaKishorM/laya)
  5. Soft-CE is already proper, so the RL term adds no calibration (#741). [github](https://github.com/NandhaKishorM/laya/issues/741) [github](https://github.com/NandhaKishorM/laya/issues/741)
- **Confidence thresholds vs option count (#394):** one threshold does not transfer across option counts. [github](https://github.com/NandhaKishorM/laya/issues/394) [github](https://github.com/NandhaKishorM/laya/pull/378)

  | | 3 options | 20 options |
  |---|---|---|
  | Accuracy | 0.917 | 0.583 |
  | Gate at 0.85 selects | 3/12 | 9/12 |
  | Precision of selected answers | 1.000 | **0.556**, below the model's own accuracy |

  The fix (0.3.24, PR #853) is per-bucket abstention thresholds via `fit_abstention_thresholds`, plus histogram binning. [github +3](https://github.com/NandhaKishorM/laya/pull/853)

### 3.4 Accuracy and latency reference

**Accuracy:**
- **typed-decisions** (400 cases, 2,000 decisions):

  | Model | Accuracy | Soft accuracy | Brier |
  |---|---|---|---|
  | `laya-typed-decisions` | **0.766** | 0.471 | 0.062 |
  | Base `laya` | 0.362 | — | — |
  | Jev 1.13.0 (published) | 0.727 | 0.580 | 0.148 |

  Baselines: majority class 0.461, [flowtivity](https://flowtivity.ai/blog/laya-open-source-jev-alternative/) random 0.318. Small discrepancies across files: base `laya` appears as 0.361 in BENCHMARKS.md, and multilingual as 0.342 vs 0.352 in different tables. By primitive: `noul` 0.857, `choice` 0.733, `score` 0.723. [huggingface +2](https://huggingface.co/convaiinnovations/laya)
- **SST-5 ordinal:** 0.372, the weakest primitive. [huggingface](https://huggingface.co/convaiinnovations/laya)
- **Banking77:** 0.425 vs Jev 0.870. [huggingface](https://huggingface.co/convaiinnovations/laya) [github](https://github.com/NandhaKishorM/laya/blob/main/BENCHMARKS.md)
- **Languages clearing 3× random (multilingual/routed):** 45/51 on the convaiinnovations/laya HF card table and BENCHMARKS.md (English alone: 23/51); the current GitHub README says **48/51**. [github](https://github.com/NandhaKishorM/laya) These conflict.

**Latency:**
- **T4:** 39.5 ms (English) / 32.8 ms (multilingual) for 1 question; [aiweekly](https://aiweekly.co/alerts/convai-ships-laya-a-421m-modernbert-decision-model-apache-20) [github](https://github.com/NandhaKishorM/laya) 103–332 questions/s when batched. [huggingface](https://huggingface.co/convaiinnovations/laya)
- **CPU:** the card gives 193–464 ms. [huggingface](https://huggingface.co/convaiinnovations/laya) [github](https://github.com/NandhaKishorM/laya) A separate m7a.xlarge run (laya 0.3.20) measured **580 ms English / 193 ms multilingual** for 1 question, [github](https://github.com/BrennanTheSecond/EventScraper/issues/10) so the English upper bound on CPU is higher than the card states.
- **Reload cost** with `max_loaded=1`: 7.4 s median on CPU, 10.3 s on T4. [huggingface](https://huggingface.co/convaiinnovations/laya) [github](https://github.com/NandhaKishorM/laya)

### 3.5 Issue ledger

| # | Finding | Status |
|---|---|---|
| #156 | `noul` with `false:`/`true:` (or yes/no) labels returns the negative label regardless of state, at confidence 1.0000. Criteria-less `noul` on English always answers "no". | `labels` override (#163) and criteria-key guard (#249). The weights still need a retrain; the workaround is a 2-option `choice` with neutral keys A/B. |
| #185 | `act_probability` reads 1.0 for almost every input. Raw logits run *against* correctness (AUROC **0.30**, n=396); `confidence` reaches AUROC 0.77. Cause: the head output is about 300× the encoder scale (|CLS| 10,838 vs 35.6) with no final norm, giving act logits [4499.5, −3677.2]. [github](https://github.com/NandhaKishorM/laya/issues/185) [github](https://github.com/NandhaKishorM/laya) | Open. PR #192 proposed a LayerNorm before `act_head`. [github](https://github.com/NandhaKishorM/laya/pull/192) Do not gate on it. |
| #131 | Multilingual score-level first-slot deficit (above). [github](https://github.com/NandhaKishorM/laya/issues/131) | Open pending retrain. |
| #394 | Thresholds do not transfer across option counts. | Fixed by #853 (0.3.24). [github](https://github.com/NandhaKishorM/laya/releases) |
| #790 | INT8 collapse. | Default changed to per-tensor (0.3.23). [github](https://github.com/NandhaKishorM/laya) |
| #123 | Model construction crashed on Windows + Python 3.14. | Fixed in 0.3.7 by #195. [github](https://github.com/NandhaKishorM/laya) |
| #649 | A GPU OOM fallback moved the shared model under in-flight requests. | Reader-writer gate (0.3.23). [github](https://github.com/NandhaKishorM/laya) |
| #812 | `/health` leaked internals to unauthenticated callers. [github](https://github.com/NandhaKishorM/laya) | Fixed in 0.3.23. |
| #825 / #848 | `predict_long` tokenizer "Already borrowed" error; `Router.load` lock contention. [github](https://github.com/NandhaKishorM/laya) | Fixed in 0.3.24. |
| #826 / #828–830 | Calibration save atomicity; non-finite `hooks_timeout`; `hooks_installed` sequence handling; a NaN metric could pass an eval gate. [github](https://github.com/NandhaKishorM/laya) | Fixed in 0.3.24. |
| #741 / #238 | The RL term adds nothing over soft-CE; the task is supervised. [github](https://github.com/NandhaKishorM/laya/issues/238) [github](https://github.com/NandhaKishorM/laya/issues/741) | Acknowledged; recipe unchanged. |

Other operational traps:
- `laya.load()` can deadlock if TensorFlow is installed; set `USE_TF=0`. [huggingface](https://huggingface.co/convaiinnovations/laya)
- `torch.compile` warm-up takes about 46 s. [github](https://github.com/NandhaKishorM/laya)
- I did not obtain the HF Community-tab contents (30 discussions on `laya`). Everything here comes from GitHub issues.

---

## Recommendations for a lightweight rebuild

1. **Keep the core idea:** one `[MASK]` marker per option, a gather, a scalar scorer, and a softmax over each question's mask. It gives schema-at-request-time for free.
2. **Use the parallel option layout from day one:** shared position ids and no attention between options. This removes the measured [+1.68 … −1.91] slot bias by construction, and you should also shuffle options during training.
3. **Normalise the head output:** add a final LayerNorm, avoiding #185. Drop the act head and instead learn per-bucket abstention thresholds on held-out data.
4. **Train with soft-CE**, optionally adding a directly differentiated RPS term for ordinal questions. Skip the REINFORCE estimator unless your reward is non-differentiable.
5. **Calibrate post-hoc:**
   - Fit one temperature per (type, option-count bucket) on a true holdout, clamped to the same bounds you serve with.
   - Fit in the dtype you serve: fp16 rather than bf16.
   - Report `max p` as the gating quantity.
6. **Encoder choice:** for "lightweight", start from mmBERT-small/base or ModernBERT-base.
   - The multilingual 322M model is already about 2.2× faster than the English one on a T4 for batched work, per the convaiinnovations/laya HF card (10 questions batched: 72.3 ms vs 158.6 ms).
   - Most of Laya's capability on new tasks came from **task fine-tuning**: the zero-shot base sits below the majority-class baseline on typed-decisions, and the shanaka95/laya-fintiment HF card likewise reports financial sentiment rising from 0.7024 zero-shot to 0.9486 after RLCD fine-tuning.
7. **Shared-state encoding for many questions:** encode the state once and attach per-question option blocks with block attention. This avoids Laya's per-row state re-encoding, which makes cost roughly linear in question count.
8. **Quantize weight-only:** W8A16, or SmoothQuant if you need W8A8. Gate any release on agreement with fp32 over a real decision set, not on a toy graph.

## Caveats

- **Not verified from primary source code:**
  - The verbatim `rlcd_loss`, `sigma_at`, `rl_common.py` and the notebook's training cell.
  - The notebook's actual w_sph (0.5 or 0.75).
  - The act-head loss weight.
  - The teacher model's identity.
  - The full base-model training-data list.
  - Contents of the HF Community tab.
  
  These figures come from issues or PRs that quote or describe the code.
- **Self-reported figures:** most benchmark numbers are the maintainer's own. Jev figures are third-party published, not head-to-head; issue #776 reports an independent reproduction of four headline claims to within 0.0003. [github](https://github.com/NandhaKishorM/laya/issues) [github](https://github.com/NandhaKishorM/laya/blob/main/BENCHMARKS.md)
- **Weight of the author's post:** the Dev.to post conflicts with the repo on hyperparameters, CE usage and option shuffling. Weight it below the code and issues.
- **Moving target:** the repo is evolving quickly (0.3.28/0.3.29 at the time of writing), and several fixes are runtime-only while the checkpoints are unchanged.