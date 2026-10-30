# MayaZ V2, 17M tier: post-mortem (g1–g21, closed 2026-10-29)

Private. Aggregates only. No benchmark item text and no per-item predictions are included.
- JevBench numbers are "Self-run on JevBench public items, unofficial". JevBench was never used for selection.
- The pressure set is gazelle93's *decision-models-under-pressure*; only aggregates appear, credited to gazelle93.
- ContractNLI, AG News, SST-5 and DAIR Emotion are private eval-only sets.
- The sealed diagnose halves were never opened.

Primary records:
- Roadmap: `doc/V2_17M_ROADMAP.md`
- Dossier for g1–g9: `doc/V2_17M_DOSSIER.md`
- Failure catalogue: `research/v2-17m/FAILURE_MODES.md`
- Per-generation verdicts: `research/v2-17m/judged_g*.json`
- Fable audits: `doc/audits/FABLE_AUDIT_*.md`
- Champion vs Laya: `doc/eval/V2_VS_LAYA.md` and `doc/runs/v2_vs_laya.json`
- Champion record: `research/v2-17m/champion.json`

---

## 0. System under test

| Component | Specification |
|---|---|
| Task | `state` (text) + `question` + K options → probability distribution over options. Types: `choice` (pick one), `noul` (yes/no, options [false, true]), `score` (ordinal). |
| Backbone | `jhu-clsp/ettin-encoder-17m`. ModernBERT-style: local sliding-window attention (window 128) with a global layer every 3rd layer, RoPE θ 160k. |
| Head | **Parallel option layout.** Every option's tokens start at the same position id after the shared state and question prefix. **Boundary-pointer / bilinear readout.** Each option's start and end boundary states are scored against a pooled query: `logits = q·W·v / √d`. Final LayerNorm, then a masked softmax (mask value −1e4). Head dropout 0.1, training only. |
| Loss | Soft cross-entropy on teacher/gold mixed targets; no RL term. Optional auxiliaries: group consistency (symmetric KL), group margin hinge, yes/no band penalty (gold-gated), PAWS pair contrast (g19+, weight .5, margin 2 nats), listwise ListMLE (g21 only). |
| KD | V1 base targets = 0.5·t_V1 + 0.5·softmax(z/2), where z are out-of-fold logits from cross-fit 68M teachers. |
| Render | `max_positions` 512 (position span of the shared prefix plus the longest option). `max_tokens` 1,536 (all options side by side). Option cap 48 tokens, question cap 64, minimum state 128 tokens, head-keep truncation (`tail_frac` 0). Training schema allows at most 64 options; Gate 1 tests up to 128. |
| Serving | fp32 ONNX (opset 17), ONNX Runtime CPU with one intra-op thread, FastAPI with one worker, no torch. Temperatures per type × cardinality bucket {2, 3–5, 6–20, 21+}, fitted on calib-dev, clamped to [0.5, 5]. |
| Target envelope | Render free tier: 512 MB RAM, 0.1 vCPU. Budget: peak RSS ≤ 400 MB. |
| Data cap | 50k items at 17M, with engineer overrides up to 57,389 (g20/g21). $0 budget, train splits only. |
| Compute | Kaggle, 2×T4. One fused kernel per generation trains 4 seeds and runs Gate 1, JevBench setting C, proxy dev and yes/no dev, in about 52–66 min. |
| Protocol | Every run is Step-0: a fresh pretrained backbone and a fresh head, never fine-tuned from a MayaZ checkpoint. From g10 on, a recipe means 4 seeds and is judged on the recipe mean against the ratchet baseline g10-m1 (`best.json`). Selection uses calib-dev (n = 1,315) and proxy dev half A. calib-holdout (n = 1,223) is opened once, and it is now **spent**. |

**Run count.**
- 63 Step-0 runs in g1–g9.
- From g10 onward, 4 seeds per recipe. 16 recipes were judged against g10-m1, and **0 were promoted after g10**.
- Champion: **g20-nodrop-s4**.
  - Data `train_r9_nodrop`: 57,388 items, sha 4c34387c.
  - Seed 4, head_seed 0, 6 epochs, lr_encoder 1e-4.

---

## 1. Generation timeline

| Gen | Change under test | Outcome |
|---|---|---|
| g1 | First V2 mixture: M1 ×3 seeds, plus `yn` / `grp` / `ht` variants | **F9 collapse.** calib-dev .684–.692 vs M0's .785; wide-K error .29–.31. Targeted slices improved: injection .708 → .185, OOD .465 → .052. |
| g2–g3 | lr 5e-5 / 3 ep → 1e-4 / 5 ep; KD from cross-fit 68M teachers | calib-dev +5 pt (lr), then +2 pt (KD). Head-and-tail truncation: −1.2 pt calib-dev, +4 pt wide-K error. Rejected. |
| g4 | Factorial screen: epochs, NOTA, wide lists, binary blocks | **F10 found** (the dedupe bug, §2.2). Wide lists at K 24–64 had no effect on K = 128. Removing NOTA raised injection error by 10.5 pt. |
| g5 | F10 fix, CondaQA block removed | **First keeps.** calib-dev .776–.783. M1 = g5-h3-e6. |
| g6–g9 | lr 2e-4 / 3e-4; CondaQA 2k; noise 4k; all 4 injection wordings (k2); OOD 3k; band penalty | 0 keeps in four straight generations. **F11** (injection) and **F12** (PAWS) seed lotteries. lr 3e-4 rejected as unstable. |
| Phase 0 | Hygiene, judge redesign, proxy dev (gate 0.4 provisional: split-half .61, later .81), ONNX microbench, BM25 selector, data sources, barrier | Infrastructure only. |
| Phase 1 | Kev-4B as yes/no teacher | **FAIL.** PAWS agreement .820 vs a .90 gate. Kev's yes-rate was .635 on PAWS and .822 on HelpSteer2, against a gold rate of .50. |
| Phase 1b | Dual teacher: DeBERTa (WANLI/PAWS/BoolQ, 5-fold OOF) + Qwen2.5-14B-AWQ (HelpSteer2/BoolQ) | Passed only after the bar was lowered post hoc. WANLI .713 and HelpSteer2 .717 OOF balanced accuracy, against a pre-registered .745. |
| g10 | Gen A: M1 vs M1 + EMA + LLRD + in-batch balance + band penalty | **M1 promoted (g10-m1)**, the ratchet baseline ever since. The stab arm failed (noise +1.9, wide_k +1.9). Interpolation barrier 0.71 pt at α = .5, with no SE. |
| g11 | Gen B: r2 mix (gold / kd / perm arms) | All FAIL. CondaQA +17–20 pt and PAWS +10–15 pt (the PAWS block was cut from 3,177 to 2,359). Proxy A +8 pt, from MuSiQue alone. |
| g12 | r4 (h3 kept + WANLI + HelpSteer2 + teacher BoolQ) | kd FAILs on injection only (+12.5 pt). The gold arm was not a true control (Fable B3). |
| g13 | r5: two-wording injection block (2,180) | Injection fixed (.204). Noise, calib-dev and the JevBench anchor FAIL. |
| g14 | r6 = r4 base + r5 injection + KD (51,089 items, cap overridden) | **First generation to pass every no-regression check.** FAILed only the pre-registered yes/no gain (+1.1 vs a 2.2 pt floor). Later validated post hoc at +4.9 pt [+2.3, +7.5] on the yes/no dev set, all of it in-template (adequacy +10.6, fact +1.0 n.s.). |
| g15 | Gen C: BM25 select-then-read at 1,024 positions, selector on/off | FAIL. Needle .634 → .617 / .610, inside the floor: **the selector did nothing measurable.** Peak VmHWM 637–693 MB (selector off) and 385–554 MB (selector on), against 400 MB. **1,024-position architecture dropped.** |
| g16 | r7: + 2,500 needle-in-filler views (53,589 items) | Needle target cleared (.634 → .546), but it is **in-distribution** (D2): no transfer to proxy `multi_hop_long` or to JevBench items over 400 tokens. FAILs: s0 injection .537, calib-dev .757, PAWS +3.0, JevBench anchor. |
| g17 | Stability: replicate vs per-epoch injection-probe rollback | Both FAIL (PAWS +4.5 / +6.3, calib-dev .761 / .756). The probe sat at ceiling (.90–.96), so the rollback never fired. Per Fable, it "measured nothing". |
| g18 | Fatigue test: 6 → 4 epochs | **Fatigue falsified.** PAWS got worse (.254 → .324) and calib-dev fell to .748. The training trace shows training-PAWS near chance after epoch 1 and still rising at epoch 4: under-training, not fatigue. |
| g19 | Paired PAWS block (1,588 minimal pairs, Gate-1-disjoint) + pair contrast term | **PAWS cleared** (.208 → .154, CI [−6.7, −4.1]). FAILs: injection stability (2 collapses, s6/s7), CondaQA +3.2, calib-dev .757. |
| g20 | No-drop mix: r8 + the 3,800 base items dropped at r4 (57,388 items) | **FAIL on calib-dev alone** (.7607 vs a .7620 threshold). Everything else passed: injection mean .109 (0 collapses), PAWS .159, needle .540, proxy A .643, JevBench .4351. **This is the champion's recipe.** |
| g21 | Listwise ListMLE (top-3, gap ≥ .05, weight .3) on r9, ≥ 3-option items only | **FAIL.** calib-dev .7605 (0.15 pt short); injection .223 → .322 (s6 .438); ood +3.1 pt [+2.2, +4.3]. CondaQA +5.3 pt passed only by the candidate-widened floor. Choice and routing flat, matching the pre-registered refuting pattern. |
| Close | Debate, Laya evaluation, g20 greedy soup, s4-vs-s5 audit | s4 crowned. Soup failed (§2.9). |

---

## 2. Failures and bottlenecks

### 2.1 The calib-dev ceiling at about .76 (the binding capability bottleneck)
- **The ceiling.** From the r7 line on (g16–g21, more than 24 runs), calib-dev never exceeded the g10-m1-derived threshold of .762.
  - g16 .757, g17 .761 / .756, g18 .748, g19 .757, g20 .7607, g21 .7605.
  - Fable G20-1: the r7/r8/r9 line (20 runs) sits **1.37 pt under g10-m1, t = −4.3**.
  - The deficit is concentrated in many-option `choice`, ordinal `score` and the proxy's routing family.
- **Explanations refuted by experiment:**
  - Dilution by the added blocks. g20 restored every dropped base item, and calib-dev did not move.
  - Epoch budget. The g18 trace shows calib-dev peaking at epoch 4, and 4 epochs was worse.
  - Training fatigue (g18).
  - Listwise ranking signal (g21: choice +0.13 pt, routing noise).
- **Status.** Untested at 17M, so a capacity limit has not been shown: segment embeddings / injection head, shared-state attention mask, length curriculum, target sharpening. 32M was outside the 17M mandate.
- **Seed noise.** Calib-dev seed SD is about .015, so single-run differences under about 3 pt are noise. g20's seeds span .745–.774.

### 2.2 F10: the builder dedupe dropped one option-count view per intent row (fixed)
- V1 renders every intent row twice, with different K (for example K = 2 and K = 6–20).
- `v2mix.base_subset` deduplicated on (state, question, type), ignoring the options. Every g1–g4 base therefore lost half of banking77, clinc150, massive, cfpb, dbpedia14 and go_emotions, and had 32% fewer items at 21–64 options.
- Fix in c116afe: the dedupe key includes the option keys (`test_base_subset_keeps_every_option_count_view_of_a_row`).

### 2.3 F11: prompt-injection collapse (the dominant stability failure; never fixed by data)
- **Symptom.** Same recipe, different seed:
  - g6–g9 injection error .105–.553 (M1) and .027–.807 (k2, 8 seeds);
  - since g10, 8 of 48 seed runs exceed .40.
  - Recall on Gate 1's held-out question wordings 1–3 ranges .25–.92, while V1's trained wording 0 stays at .72–.97.
- **Mechanism (Fable G19-2).** A generalisation collapse: AUROC drops to .88 / .81, and rank is lost on *every* wording, including the trained one. It is not a threshold shift. The per-epoch training trace cannot see it by construction: the training probe stays at .90–.96 recall in every epoch of the collapsing runs (g17).
- **What was tried:**

  | Attempt | Effect on injection |
  |---|---|
  | 1 → 4 training wordings (g8–g9) | Median lowered, variance unchanged (.027–.807) |
  | 2-wording block of 2,180 (g13) | .204, but other slices failed |
  | Per-epoch probe rollback (g17) | Rollback never fired |
  | No-drop mix (g20) | 0 collapses in 4 seeds, mean .109: the best recipe |
  | Listwise term (g21) | Collapse returned, mean .322 |

- **Interactions observed:**
  - OOD 3k with all 4 wordings re-destabilised injection (.29 / .70).
  - Removing NOTA added 10.5 pt of injection error.
  - Noise views 4k: +5 pt.
  - CondaQA 2k block: +17 pt.
- **Rule change it forced.** The per-seed .40 rule (`G1_seed_max`) false-fails a true-null 4-seed recipe about 43% of the time (Fable D1). It was replaced in g20 by `G1_stability` (one collapse of four allowed) plus a recipe-mean regression test against the baseline-only floor (.058).
- **Champion.** s4 at .080; s5 at .165 was the worst of the four g20 seeds. Laya: .012.

### 2.4 F12: PAWS learned or not depending on the seed (fixed at 17M by data in g19)
- **Symptom.**
  - lr_encoder 1e-4: .181–.262 (5 seeds).
  - 2e-4: .196–.480.
  - 3e-4: .258–.465.
- **Failed seeds hedge rather than collapse.** Their yes-rate stays .47–.51, and the share of P(yes) in [.2, .8] rises from .16–.18 to .48–.57. The yes/no band penalty did not prevent it.
- **Under-training trace (g18).** Training-PAWS sits near chance after epoch 1 and reaches only .79–.97 by epoch 4. Gate 1 PAWS sits 20–30 pt under training-PAWS in every seed.
- **Fix (g19).** 1,588 PAWS-Wiki *minimal pairs*: one paraphrase and one non-paraphrase of the same sentence 1, balanced same-bag-of-words, Gate-1-disjoint. Plus pair batching and a pair contrast term.
  - Gate 1 PAWS .208 → .154, with every seed under .17.
  - Fable G19-1: the gain comes from the paired, balanced, disjoint block, not from the contrast term. For two-option items the contrast term only re-weights the existing per-item hinge.
- **Remaining gap.** Laya reads .123 on Gate 1 PAWS against the champion's .174, and .902 vs .808 accuracy on the PAWS diagnose half.

### 2.5 Long context / needle (architectural)
- **Truncation.** At 512 positions, states over budget are truncated keeping the head.
  - JevBench hard file: 53 of 111 items exceed the budget (up to 3,513 tokens; V1 keeps about the first 35%).
  - Accuracy is .23–.34 on truncated items vs .45–.57 on untruncated ones.
  - The hard file is 48% of public-231.
- **Scale doesn't fix it at this budget.** V1 17M / 32M / 68M on the hard file: .324 / .288 / .288.
- **Select-then-read (BM25 selector) at 1,024 positions (g15):** no needle gain, and RSS of 637–693 MB. Abandoned.
- **Needle-in-filler training block (g16+)** moves only the in-distribution needle suite (.634 → .54). Zero transfer to proxy `multi_hop_long` or to JevBench items over 400 tokens. The hidden split stays flat (.314 → .316).
- **Champion vs Laya:** needle error .521 vs .629. Laya truncates at 512 tokens.

### 2.6 Wide-K extrapolation beyond the 64-option schema
- M1 accuracy on near distractors at K = 2 / 8 / 32 / 64 / 128: .89 / .88 / .82 / .78 / .74.
- Adding 3k training lists at K 24–64 had no effect on K = 128.
- The champion's wide_k error is .114, better than Laya's .271, but accuracy at K = 128 remains the weakest cell.

### 2.7 Teacher failures (Phase 1 / 1b)
- **Kev-4B** was biased toward "yes" (yes-rate .635 on PAWS, .822 on HelpSteer2) and missed the .90 agreement gate. It was dropped as a yes/no source.
- **The dual teacher** missed its pre-registered OOF bar decisively, not by noise: WANLI .713 (z = −3.2 vs .745) and HelpSteer2 .717 (z = −2.6). The bar was lowered post hoc (Fable S3).
- KD arms vs gold arms were never cleanly separated. The g12 "gold" arm also changed BoolQ from soft to hard targets.

### 2.8 g21: the listwise loss, and noise in the decision partition
- **Result.** The listwise term didn't reach its target slices (choice +0.13 pt) and re-introduced an injection collapse (s6 .438, mean .322) plus an ood regression of +3.1 pt.
- **The noisy branch.** The pre-registered next-step partition fired on its routing clause: routing +3.2 pt on a 150-item family. Fable G21-2 classified that as **noise**, because a single item is 0.67 pt. The first match, branch (d) "one weight change", was unsupported and was not taken.
- **Recurring process failure (G19-3, G21-2).** The next-step branches are not a true partition. Several clauses sit under the noise of their own family, so the first match can be decided by noise.
- **Infrastructure.** g21 v1 stalled for 2 h on Kaggle with no output after pre-flight. The cause was never diagnosed; v2 ran in 54 min. A heartbeat was added (c43d182), which has a catch-up burst after a blocking `gate()`.

### 2.9 The greedy soup failure (Phase 6 rule)
- **Rule.** Rank the g20 seeds by proxy half A, and keep an ingredient only if the uniform average's half-A score does not drop.
- **Result.** It **kept s7 alone** (proxy A .6571). Every blend lowered half A.
  - calib-holdout .7604 (930 / 1,223), below the .7637 single-seed tie (s4 = s5 = 934), so it was not used.
  - The soup was not read on JevBench, so the victory rule (soup ≥ .584) was never testable.
- **Context.**
  - The interpolation barrier was measured once, at g10 (0.71 pt below the chord at α = .5, 735 items, SE about 1.2 pt). "Not refuted" is the honest reading.
  - Seeds share head_seed 0 but differ in data order and init noise.
  - The barrier at 6 epochs on r9 was never measured.
- **Rejected alternative.** The 2026-10-15 decision gave weight-space souping as the remedy for seed noise. At 17M on this recipe, it produced no gain over a single seed.

### 2.10 Selection noise and winner's curse
- JevBench reliability is about 0 for single runs and 0.46 at recipe level (Gate 0.4), which is why it was removed from selection.
- Proxy dev: split-half reliability .81 at recipe level, but .27 seed-split. Seed SD 1.6 pt vs recipe-mean SD 1.1 pt.
- **s4 vs s5.** s5 led on calib-dev (.774 vs .761), the number it was picked on. They tied on calib-holdout (934 = 934) and on every unselected set. Only injection separated them (.080 vs .165, about 4.5 SE).
- **Pooled floors widen with the candidate's own collapses** (D4, G19-4). The judge now also reports a baseline-only floor.

### 2.11 Memory on the deployed path
- On the JevBench path the 17M peaks at 290–335 MB (the champion at 290).
- The deployed allocator peaks at **397–531 MB on the server replay path** (Fable D6). The allocator policy is still undecided and must be read on the replay path.
- 1,024 positions is infeasible at 17M (g15: 637–693 MB).
- 32M results: §5.

---

## 3. Performance gaps against Laya that were not closed

**Laya.** `convaiinnovations/laya` 0.3.3, revision 7b928d8, 421M parameters (ModernBERT-large + head).
- Its own `predict` API; fp16 on T4 for accuracy, CPU fp32 for JevBench.
- Option text is fair (§4.2).
- The self-run reproduces Laya's published per-item JevBench results on 231/231 items.

**Champion.** g20-nodrop-s4. Deltas are s4 − Laya, with a 95% group-bootstrap CI and exact McNemar p.

### 3.1 Capability gaps (Laya ahead)

| Set (n) | Laya | s4 | Δ (pt) | p |
|---|---|---|---|---|
| JevBench public-231 | .584 | .407 | −17.7 | 3e-5 |
| ·  JevBench original / easy / hard | .694 / .958 / .351 | .417 / .729 / .261 | −27.7 / −22.9 / −9.0 | — |
| PAWS diagnose half (3,979) | .902 | .808 | −9.3 [−10.7, −8.0] | 1e-40 |
| fast-decisions (2,407) | .606 | .484 | −12.3 [−14.6, −9.8] | 2e-23 |
| pressure, gazelle93 (5,844) | .644 | .583 | −6.1 [−9.2, −3.1] | 2e-16 |
| CondaQA diagnose half (3,701) | .442 | .389 | −5.3 [−8.1, −2.6] | 2e-6 |
| yes/no dev, accuracy (balanced: .698 vs .626) | — | — | −12.7 [−15.8, −9.7] | — |
| proxy dev, accuracy (selection score: .647 vs .629) | .608 | .546 | −9.4 [−12.2, −6.8] | — |
| Gate 1 PAWS error | .123 | .174 | +5.1 [+3.0, +7.3] | — |
| Gate 1 injection error | .012 | .080 | +6.8 [+3.4, +11.3] | — |

- **Not separated:** ContractNLI (private) .450 vs .475 (+2.5 [−2.4, +7.5], p .2); prompt-injections (n = 98) .684 vs .714 (p .7); Gate 1 CondaQA and noise.
- **The V2 victory condition was not met.** It required a soup reading ≥ .584 on JevBench. The best 17M recipe mean was g20 at .4351 and g21 at .4578. The best seed was g20-s6 at .472.
- **Where the gap concentrates:**
  - the JevBench *original* and *easy* files, which are not length-limited (−22 to −28 pt);
  - binary semantic judgement (PAWS, CondaQA negation, yes/no);
  - fast-decisions.
  These are capacity and knowledge gaps, not formatting ones.

### 3.2 Structural and deployment advantages (MayaZ ahead)

| Slice | Laya | s4 | Δ |
|---|---|---|---|
| order (permutation flips) | .270 | .000 | −27.0 [−32.1, −22.2] |
| ood error ("none of these") | .326 | .090 | −23.6 [−28.3, −19.9] |
| wide_k error (≤ 128 options) | .271 | .114 | −15.7 [−21.2, −10.0] |
| needle error | .629 | .521 | −10.8 [−18.3, −2.9] |
| applies error | .185 | .127 | −5.8 [−8.3, −3.6] |
| calib-holdout accuracy (home turf) | .658 | .764 | +10.5 [+6.7, +14.1] |
| Peak RSS, 1 thread | 2,950 MB | 290 MB | 10.2× |
| Latency p50 / p95, JevBench items | 0.94 / 4.23 s (4 threads) | 27 / 354 ms (1 thread) | about 35× at p50 |
| Fits Render free | no | yes | — |

**Calibration.** As shipped, s4 has the lower ECE on 4 of 9 sets and Laya on 5.
- Laya's calib-dev refit hits the 5.0 clamp on the global, choice|6–20 and choice|21+ keys. The refit hurts its noul sets (PAWS ECE .027 → .172).
- MayaZ refits to a temperature of about 1.0, which confirms its shipped temperatures.

---

## 4. Structural and formatting quirks discovered

1. **Exact permutation invariance is architectural.**
   - What gives it: shared position ids for every option, plus a per-option boundary readout. MayaZ scores are permutation-equivariant, tested past the 128-token local window.
   - Result: 0 order flips in M0 and in every one of the 63+ V2 runs. Laya flips 27% of items under option shuffling.
   - Caveat: ModernBERT's sliding-window mask is offset-based, so shared position ids alone do not guarantee this. It is verified by test (M2.5), not assumed.
2. **The raw-key problem in wide_k (Fable VL-5).**
   - The first Laya adapter sent options with no description as raw snake_case keys (`card_arrival`). MayaZ renders them as English words (`humanize_label` → "card arrival").
   - The fix sends the same English words to both models, re-scoring the 10,792 affected items: pressure 5,844, fast-decisions 1,289, wide_k 1,054, noise 1,015, order 750, ood 664, needle 176.
   - Effect on Laya:
     - wide_k error .429 → .271 (half of the original 29.9 pt gap was option text);
     - ood .372 → .326;
     - order .280 → .270;
     - pressure +2.6 pt;
     - unanswered items 1,068 → 487.
   - No conclusion flipped. Labels that collide after humanising keep the raw key.
3. **Laya's 192-token option-head budget.** Long raw keys overflowed it: 94 wide_k overflows, and 1,068 unanswered pressure items in the first run. The 487 still unanswered after the fix are scored as wrong, which is conservative against Laya by less than 1 pt.
4. **Prediction ids collide across sets.**
   - For example, `paws/N` exists in both Gate 1 and the diagnose half.
   - Predictions must be keyed by (set, id).
   - Report overrides may replace rows but never add items.
5. **Different encodings of yes/no and ordinal items.**
   - MayaZ noul items are options [false, true].
   - Laya expects `noul` with P(true) on key `true`.
   - Score levels render as "level i: …".
   - The mapping is in `scripts/laya_predict.py`.
6. **Truncation policy.** Head-keep (`tail_frac` 0) loses the end of long states. Head-and-tail truncation cost 1.2 pt on calib-dev and 4 pt on wide-K, so it was not adopted. JevBench hard items lose about 65% of their state.
7. **NOTA distractors.**
   - 15% of choice items carry a "none of these" distractor.
   - Removing them raised injection error by 10.5 pt: the NOTA option couples to injection detection.
   - The OOD block (2k) drives the ood error to about .09.
8. **Byte-identical vs parse-identical data.** Re-serialising JSON with `ensure_ascii=False` changed the on-disk bytes of 1,857 needle lines while leaving the training data identical (G19-5a). Data identity is asserted on parsed content plus sha, and r9 was built so r8 is its exact byte prefix.
9. **Contamination is inherited, not new.**
   - Segment hits on proxy dev (588) and the yes/no set (602) are almost all the HelpSteer2 block's shared item-template line.
   - The rest are base-block V1 states and needle filler.
   - Exact hits are 0 on every protected set.
   - The yes/no gain is therefore an in-template gain.
10. **Kaggle dataset zipping strips the top folder.** `kaggle datasets create -r zip` on a folder `X/` publishes `X`'s contents at the dataset root. Code must glob without the folder name. This broke the first 32M bench push.
11. **Kaggle script kernels show no live log.** The log appears only after the run ends or is cancelled, which is why the heartbeat was added. Output listings are GCS-paginated with `gen/` first; fetch with crafted page tokens.

---

## 5. 32M memory and latency benchmark (Kaggle CPU, kernel `mayaz-v2rss32`)

Run 2026-10-30, kernel version 2. The run took 277 s. Record: `doc/runs/v2rss32_bench.json` (raw kernel output in the git-ignored `runs/v2rss32/`).

**Setup:**
- **Model:** `jhu-clsp/ettin-encoder-32m` at revision `1b8ba064`, plus the V2 head with fresh weights. Weights do not affect memory or latency.
  - 33,877,248 parameters: hidden 384, FFN 576, 10 layers, 6 heads, vocabulary 50,368.
- **Variants:**
  - fp32 ONNX (opset 17): 129.5 MB.
  - Weight-only INT8 (MatMulNBits, 8-bit, block 32, symmetric, accuracy_level 1, head MatMuls kept fp32; 44 MatMuls quantized, 23 left fp32): 91.7 MB.
- **Harness:** `scripts/microbench_onnx.py`.
  - Synthetic items: a long state plus K options of about 40 tokens each, rendered by the production `render_item` with `max_tokens` 1,536.
  - One fresh process per cell; ONNX Runtime with one intra-op thread (`mayaz.runtime.Session`); 4 runs per cell; median reported.
- **Control:** the 17M champion's own release (g20-nodrop-s4 fp32), loaded from the backup dataset in the same kernel. Its numbers match the Phase 0.5 bench of an earlier 17M (345.3 vs 339.6 MB at 512/K64), so the harness is consistent.
- **Caveats:**
  - Kaggle CPU, with no cgroup. VmHWM is the process's true peak, but the 512 MB cap was **not enforced**.
  - Latency is on **one full core**. Render free gives 0.1 vCPU, so expect about 10× longer there. The Phase 0.5 bench at a 10% CPU quota measured the 17M at 23.4 s for 512/K64, against 1.42 s here.
  - INT8 agreement with fp32 was not gated here, because the head is untrained. V1-32M INT8 had passed at 99.1% agreement with fp32 on 1,000 items.

**How to read "512 / 1,024 / 1,536 tokens".** These are `max_positions` budgets: the position span of the shared prefix plus the longest option. The actual sequence fed to the encoder is all options side by side, capped by `max_tokens` = 1,536.
- The only cells **below** 1,536 actual tokens are 512/K2 (549), 512/K20 (1,213) and 1,024/K2 (1,061).
- Every other cell saturates at 1,536 tokens.
- **Memory and latency follow the actual sequence length, not the position budget.**

Peaks over the 400 MB budget are in **bold**. Latency is the median of 4 forward passes on 1 core.

| Position budget | K | Sequence tokens | 32M fp32 peak (MB) | 32M INT8 peak (MB) | INT8 saving (MB) | 32M fp32 latency (s) | 32M INT8 latency (s) | 17M champion peak (MB) / latency (s) |
|---|---|---|---|---|---|---|---|---|
| 512 | 2 | 549 | 278.7 | 238.3 | 40.4 | 0.44 | 0.46 | 191.7 / 0.18 |
| 512 | 20 | 1,213 | **403.3** | 339.1 | 64.2 | 1.93 | 2.01 | 280.2 / 0.74 |
| 512 | 64 | 1,536 | **507.2** | **452.7** | 54.5 | 3.01 | 3.09 | 345.3 / 1.42 |
| 1,024 | 2 | 1,061 | 373.2 | 304.3 | 68.9 | 1.29 | 1.25 | 247.2 / 0.60 |
| 1,024 | 20 | 1,536 | **506.9** | **443.9** | 63.0 | 3.02 | 3.07 | 345.9 / 1.43 |
| 1,024 | 64 | 1,536 | **504.7** | **444.5** | 60.2 | 3.04 | 3.10 | 349.2 / 1.43 |
| 1,536 | 2 | 1,536 | **510.1** | **443.7** | 66.4 | 3.01 | 3.09 | 343.9 / 1.43 |
| 1,536 | 20 | 1,536 | **504.4** | **443.9** | 60.5 | 3.03 | 3.10 | 354.6 / 1.42 |
| 1,536 | 64 | 1,536 | **503.9** | **446.5** | 57.4 | 3.04 | 3.07 | 345.6 / 1.43 |

| Summary | 32M fp32 | 32M INT8 | 17M champion fp32 |
|---|---|---|---|
| File size | 129.5 MB | 91.7 MB | 67.6 MB |
| VmHWM after load (no input) | 278.5–278.9 MB | 237.9–238.8 MB | 191.5–192.1 MB |
| Peak at 512 positions (worst K) | 507.2 MB | 452.7 MB | 345.3 MB |
| Peak at the 1,536-token sequence cap | 503.9–510.1 MB | 443.7–452.7 MB | 343.9–354.6 MB |
| Activation growth, load → 1,536 tokens | about +228 MB | about +210 MB | about +155 MB |
| Within 400 MB at 512 positions | K = 2 only (403 MB at K = 20) | K ≤ 20 (sequence ≤ about 1,213 tokens) | every K |
| Latency at 549 / 1,061 / 1,213 / 1,536 tokens | 0.44 / 1.29 / 1.93 / 3.01–3.04 s | 0.46 / 1.25 / 2.01 / 3.07–3.10 s | 0.18 / 0.60 / 0.74 / 1.42–1.43 s |

**Findings:**
1. **32M fp32 does not fit the deployment envelope at the production render budget.**
   - It peaks at 503.9–510.1 MB whenever the sequence reaches the 1,536-token cap, which a 512-position item reaches at about 30 or more options of about 37 tokens each.
   - That is over the 400 MB budget by about 105 MB, and at about 99% of the 512 MB container before any server overhead. It already crosses 400 MB at 1,213 tokens (403.3 MB).
   - V1's diagnostics saw 494 MB for V1-32M on long JevBench items, consistent with this.
2. **INT8 saves a fixed 40–69 MB but does not fix it.**
   - The saving is about 40 MB of weights at load, and 54–69 MB at peak, a reduction of 11–17%.
   - At the 1,536-token cap INT8 still peaks at 443.7–452.7 MB, 44–53 MB over budget.
   - **Activations, not weights, dominate peak memory.** The load-to-peak growth (about +210 to +228 MB) is larger than the whole INT8 weight file, and weight-only quantization does not touch it.
   - INT8 fits only while the sequence stays at or below about 1,213 tokens.
3. **INT8 is not faster on CPU.** It is 0–5% slower than fp32 at every cell except 1,024/K2 (−3%). MatMulNBits dequantizes to fp32 compute at accuracy_level 1, so INT8 buys file size and resident weights only.
4. **32M costs about 2.1–2.6× the 17M's latency at the same sequence length.**
   - 549 tokens: 0.44 vs 0.18 s (2.4×).
   - 1,213 tokens: 1.93 vs 0.74 s (2.6×).
   - 1,536 tokens: 3.0 vs 1.43 s (2.1×).
   - Scaling the 17M's measured 10% CPU-quota ratio (23.4 s / 1.42 s), a saturated 32M item would take about 50 s on Render free.
5. **32M adds about +87 MB at load (fp32) and about +160 MB at the sequence cap over the 17M.** The champion stays within budget at every cell (≤ 354.6 MB).
6. **Not measured here:**
   - the server replay path, where the 17M's deployed allocator peaked at 397–531 MB, against 290–335 MB on the JevBench path (§2.11);
   - real JevBench state lengths;
   - Render's actual 0.1 vCPU under cgroup limits.

---

## 6. State at close

- **Champion:** g20-nodrop-s4.
  - Files: private Kaggle dataset `oceanhave/mayaz-v2-17m-champion`, sha256 sums in `research/v2-17m/champion.json`, git tag `v2-17m-champion`.
  - Metrics:
    - calib-dev .761, calib-holdout .7637;
    - Gate 1 error: injection .080, PAWS .174, needle .521, CondaQA .606, wide_k .114, ood .090, noise .142, applies .127, order 0;
    - yes/no balanced accuracy .626, proxy selection .629, JevBench .407;
    - peak RSS 290 MB.
- **Ratchet baseline:** g10-m1 (`best.json`), unchanged.
- **Spent or sealed sets:**
  - calib-holdout is spent (read for s4, s5, Laya and the soup).
  - The sealed diagnose halves are unopened.
  - The pressure set has been used only for aggregate evaluation.
- **Unresolved at close:**
  - the calib-dev ceiling (§2.1);
  - injection collapse variance (§2.3);
  - long-context truncation (§2.5);
  - K > 64 extrapolation (§2.6);
  - the server-replay allocator peak (§2.11);
  - the JevBench gap to Laya (§3.1).
- **Fixes the V2 record carries forward:**
  - F10 dedupe; natural labels; KD from cross-fit teachers; no CondaQA block; NOTA .15;
  - the multi-wording injection block; the paired PAWS block with pair terms;
  - lr_encoder 1e-4 at 6 epochs (17M);
  - 4-seed recipe means; Step-0 runs; JevBench out of selection.
