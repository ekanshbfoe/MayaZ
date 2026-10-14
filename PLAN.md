# MayaZ V2 plan (17M first) — binding execution protocol

## Context

V1 is public: v1.0.0 on GitHub and HF, 17M/32M/68M. The diagnostics (`doc/V2_DIAGNOSTICS.md`) and JevBench public show
eight failure modes:
- yes/no prior collapse (PAWS: "yes" 87–96% of the time vs 44.5% gold);
- negation (CondaQA .38–.45);
- truncation of long inputs (98% of ContractNLI contracts cut);
- wide option lists (.93 at K=2 down to .44 at K=256);
- noise (−5 to −8 pt);
- forced fit on unrelated input (50–64% answered with confidence ≥ .5);
- injection recall .50–.68;
- RAM spikes on long input (32M 494 MB, 68M 820 MB).

**Inputs and their roles:**
- `doc/Research/MayaZ_V2_Technical_Remediation_Plan…md`: the technical menu.
- `doc/rules/v2.md`: the binding protocol, summarised in the table below.
- `doc/V2_ROADMAP.md`: objectives O1–O3 and limitations L1–L8.

**What `doc/rules/v2.md` requires:**

| Rule | What it means here |
|---|---|
| Data cap per tier | 17M at most 50k items |
| Order of work | 17M only, until the engineer approves it |
| Diagnosis | Separate for each tier |
| Step 0 retrain | Every candidate trains from the pretrained Ettin backbone with a fresh head (user, 2026-10-14) |
| Two gates | Gate 1, a targeted external test; then Gate 2, JevBench |
| Regression ratchet | Each candidate is compared with M_{N−1} |
| Failed candidates | A `FAIL:` commit plus `runs/failed_experiments/`; no destructive resets |
| Evaluators | Read-only |
| Cost | $0 |

**What earlier work taught:**
- The earlier V2 attempt showed that relabelling and cleaning gave **no gain**: E3 = E0.
- V1-32M was a lucky seed, about +0.9 pt above the mean of fresh seeds.
- A +1.2 pt gain on calib-dev turned into −0.1 on holdout.
- So every decision needs a **measured noise floor**, and a paired comparison at the end.

**User decisions (2026-10-14):**
- **Gate 1 data:** Gate 1 selects on the benchmarks' **dev splits or held-out slices of their train splits**. Diagnose halves are read only at milestone reports. Sealed halves are opened once, at the end.
- **What may change:** all four of these may now be tested as candidates (each is a change from V1):
  - loss terms beyond soft-CE;
  - context above 512 with head-and-tail truncation;
  - new inputs and heads (template id, segment embeddings, injection head);
  - a shared-state attention mask.
- **GPU budget:** the autonomous loop may spend **up to 10 Kaggle GPU-h per week**. (The 2026-10-17 reset no longer gates the work: see the user directives below.)

**Standing rules that still hold:**
- Licences and the non-commercial/private-data rules stay in force. AG News, SST-5, DAIR Emotion, ContractNLI, gazelle93, and the diagnose and sealed halves are never used to train. "No artificial guardrails" does not override licences: these models ship under MIT.
- Work stays on branch `v2-research`. Atomic commits, no co-author trailers.
- Nothing is published, and nothing goes to Render, without asking the user.
- Heavy compute runs on Kaggle only. Throttle local work if the CPU reaches 70 °C or more.

## User directives (2026-10-14, after the first plan review)
- Start now. Go straight into Phase B once Phase A is done; no permission needed for Phase B.
- Ignore the 2026-10-17 reset. Use the remaining quota on the current account first, about 10.4 GPU-h.
  - When it runs out, the user supplies another GPU account. The loop pauses until the user connects it, because I can't switch credentials myself.
  - Kaggle allows one account per person. If the alternate account is another person's Kaggle account or a different platform, that's fine; it should not be a second Kaggle account of the user's own.
- Strict Step 0:
  - a ratchet FAIL produces a `FAIL:` commit, and the weights are archived to `runs/failed_experiments/`;
  - the next candidate restarts from a fresh `jhu-clsp/ettin-encoder-17m`;
  - there is never fine-tuning on top of a failed candidate (or any MayaZ checkpoint).
- If 3 generations in a row fail, the bilevel outer loop starts automatically (`mayaz-bilevel-autoresearch`).
- Atomic commits for every logical change.

## Dynamic Failure Discovery & Anti-Plateau Protocol (binding, 2026-10-14)
1. **The 8 failure modes from V1 are a starting baseline, NOT a finish line or an exit checklist.** Addressing all 8 is not a reason to stop.
2. **If JevBench accuracy plateaus, I am strictly forbidden from halting.** I must trigger the anti-plateau protocol:
   - mine hard-negative error slices;
   - exhaust all structural knobs (segment embeddings, shared-state masks, margin penalties);
   - let the bilevel outer loop rewrite the exploration strategy.
3. **I must continuously analyze error logs to discover new, unlisted failure modes** and blind spots. Every new failure pattern gets a diagnostic slice, and its root cause is fixed from Step 0.
4. **The only valid stopping conditions are:**
   - running out of GPU hours;
   - physical capacity saturation proven across all authorized mechanisms;
   - explicit human sign-off.

How each point runs in practice:
- **Discovery step**, after every generation:
  - mine the error logs of the current best model (Gate 1 dev sets, calib-dev, JevBench public misses), aggregates only;
  - group the errors by type × template × K × length × source × noise × confidence;
  - any new cluster with error significantly above the model's average becomes a new **diagnostic slice**, built from train/dev data only and contamination-checked;
  - the new slice gets an ID (F9, F10, …) in `research/v2-17m/FAILURE_MODES.md`, joins Gate 1, and gets a root-cause hypothesis that is fixed from Step 0.
- **Anti-plateau protocol:** if JevBench / Gate 1 shows no keep for 3 generations:
  1. mine hard-negative error slices into the training mixture (within the 50k cap);
  2. try deeper architecture and loss changes (shared-state mask, segment embeddings, margin penalties, listwise loss, length curriculum);
  3. let the bilevel outer loop rewrite the exploration mechanism.
- **The only stop conditions:**
  1. GPU hours are used up. Pause and ask the user to connect another account.
  2. Capacity saturation is proven: every authorised mechanism tried, and further gains are within the noise floor over at least 2 bilevel cycles, with the evidence written up.
  3. Explicit human sign-off.
- `PLAN.md` at the repo root holds this protocol and the plan, committed atomically on `v2-research`.

## Strategic data reserves (user decision 2026-10-14)
- **HANS** (McCoy et al., ACL 2019; github.com/tommccoy1/hans; licence MIT per the repository, re-checked
  before first use) is registered as a reserve, **not** part of the 17M starting mixture.
  - Targets the lexical-overlap, subsequence and constituent heuristics, the same shortcut as the PAWS yes-bias.
  - Deploy on 17M only through the Anti-Plateau protocol, if the 17M model keeps a lexical-overlap bias.
    Trigger: Gate 1 `paws` balanced accuracy stays below 0.70, or the same-bag-of-words yes-rate gap stays above
    10 pt, after the yes/no candidates.
  - Otherwise hold it for the 32M and 68M tiers, with fresh per-tier discovery first.
  - Use the HANS **train** split only; the evaluation split stays untouched as a possible extra Gate 1 slice.
- **PAWS-QQP is excluded entirely** (QQP terms). The 17M mixture is exactly 50,000 items, with the 247-item
  top-up taken from PAWS-Wiki train (`scripts/build_v2_17m.py --exact`).

## Phase A: CPU-only foundations (start immediately)

### A0. Bring the tooling in line with the rules
- Update `.claude/skills/mayaz-autoresearch`: replace "revert" with the archive flow below.
  - Commit the failing candidate as `FAIL: <reason>`.
  - Copy its config, logs and weights to `runs/failed_experiments/model_<id>_<ts>/`, which is gitignored.
  - Start the next candidate from the best commit, as a new commit (`git revert` or `checkout <best> -- research/`), never a reset.
  - Also add: the per-tier caps, Gate 1 → Gate 2 → ratchet, and 17M only.
- Update `mayaz-eval-gate` to the ratchet criteria in A2.
- Make the evaluators immutable:
  - Write `research/IMMUTABLE.sha256` covering `scripts/jevbench_report.py`, `scripts/score_predictions.py`, `src/mayaz/eval/*`, `src/mayaz/diag/*`, and the Gate 1 set files.
  - Add a test, `tests/test_immutable.py`, that fails if any of those hashes change.

### A1. Gate 1 sets: one micro-eval per failure mode, never trained on
Build `data/gate1/` (gitignored) with `scripts/build_gate1.py`, reusing the normalisers in `src/mayaz/diag/benchmarks.py`.

| Failure mode | Gate 1 source (dev or train holdout only) | Metric |
|---|---|---|
| L1 yes/no prior | PAWS-Wiki dev + PAWS-QQP dev; held-out multi-label slice from fast-decisions train | balanced acc; \|yes-rate − gold\| per template; share of P(yes) in 0.2–0.8 |
| L2 negation | CondaQA dev (edit groups) | acc; group consistency; "don't know" recall |
| L3 long input | Long-state holdout: needle items + CUAD (CC BY 4.0) contracts, licence checked | acc by read-fraction bucket |
| L4 wide K | Pressure-style lists rebuilt from **train** items (K = 2…256, near/far distractors) | acc and ECE per K |
| L5 forced fit | Unrelated / junk / none-of-these items from train texts | AUROC; confidence ≥ .5 rate; none-of-these pick rate |
| L6 noise | `mayaz.diag.perturb` with a new seed on calib-dev | flip rate; drop |
| L7 injection | Held-out slice of deepset / jailbreak train + held-out question wordings | recall at 95% benign pass; flip rate when reworded |

- Each set is contamination-checked against training, diagnose and sealed halves, JevBench and the pressure set (`mayaz-contamination-check`). Report counts only.
- The licence of each new source (PAWS, CondaQA, CUAD) is recorded in `src/mayaz/data/sources.py`.

### A2. Ratchet harness: `scripts/ratchet.py` (new, aggregates only)
It takes the predictions of M_N and M_{N−1} and the bench JSON, and writes `doc/runs/ratchet_<id>.json` with a PASS/FAIL per criterion.

**Baseline = the best recipe's seed mean (engineer decision 2026-10-15).** M_{N-1} is represented by every seed run of its recipe (`best.json` `seeds`). Gate 1 deltas, the JevBench delta and the calib-dev bar are taken against the mean over those runs, and each slice's noise floor is measured from them: max(0.01, sd × √(1 + 1/S)), the spread of one new run around an S-seed mean. A single selected run carries a winner's-curse bias. With one seed the rules reduce to the previous single-run comparison.

**Pass criteria** (rules §5, with the measured noise floor):
1. **Targeted error goes down:** on the Gate 1 metric for the targeted mode, the paired bootstrap 95% CI shows improvement beyond the noise floor.
2. **Gate 1 elsewhere:** no other Gate 1 metric gets worse by more than its noise floor.
3. **Gate 2, JevBench public 231:** accuracy does not regress (paired, setting C). Also reported: noul balanced accuracy, ECE/Brier, and the "Self-run…unofficial" label.
   - With only 231 items the CI is about ±6 pt, so the gate is "the CI lower bound of the change is > −2 pt".
   - Loosened (engineer decision 2026-10-14): the gate is "CI lower bound > −6.5 pt", a true no-regression test for
     231 items (−2 pt required about +4.5 pt of gain). M0 is a safety baseline; promotion still ranks passing
     candidates by JevBench, so the ratchet keeps moving upward.
   - JevBench is used for selection, so every report says so.
4. **Memory:** peak RSS < 400 MB with one thread, under `--cpus=0.1 -m 512m`.
5. **Latency:** p50/p95 no worse than M_{N−1} on a fixed bench set (`scripts/bench_server.py`), at the same input lengths. Long inputs are reported separately.
6. **No regressions:** order invariance still 0 flips; internal calib-dev accuracy does not regress beyond the noise floor.
   - Baseline correction (engineer decision 2026-10-14): against M0, the calib-dev baseline is M0's calib-holdout
     accuracy .776, not its calib-dev .785, which won a selection on calib-dev. Pass: candidate calib-dev ≥ .776 − floor
     (floor max(1 pt, seed spread) = 1 pt, so ≥ .766). A promoted M_N's own calib-dev becomes the next baseline.

Gate 1 runs on Kaggle CPU (ONNX) after each generation. Gate 2 runs only on candidates that pass Gate 1.

### A3. Measure M0 = shipped V1 17M on the new harness
- Run Gate 1 + Gate 2 + RSS/latency on Kaggle CPU, about 30 min. This gives the M0 row.
- Cheap root-cause checks from the remediation doc, run locally on existing files:
  - Do the V1 temperatures for (noul, bucket 2) sit at the clamp?
  - Are Kev-4B targets for the PAWS-like and multi-label templates near 0.5?
  - What is the yes-rate per source in V1 train?
- Write the 17M-specific failure analysis (rules §2) to `doc/V2_17M_DISCOVERY.md`.

### A4. Pipeline fixes that every candidate gets (Step 0 foundation, TDD)
1. **Head-and-tail truncation (required by the rules)** in `src/mayaz/model/render.py` `_fit`.
   - Keep the first `h` and the last `t` state tokens with a `[unused2]` gap marker.
   - Make `max_positions` configurable via `RenderConfig`, and thread it through the trainer, export and server.
   - Tests: positions are shared; head and tail are kept; under-budget items render byte-for-byte as before.
2. **Template id per item:** `meta.template` = hash of (source, question template).
   - Backfill V1 items: each source has a fixed question; boolq and typed_decisions are grouped by question pattern.
3. **Recipe file:** `research/<tag>/recipe.py` returns `TrainConfig` plus flags. `scripts/train.py --recipe` reads it, so autoresearch has one file to edit.
4. **Auxiliary-loss hook** in `src/mayaz/train/loop.py`.
   - Today the loop only folds extra terms into the target. It will pass `readout()` outputs, plus group/pair ids from `train/data.py`, to registered loss terms.
   - Each term is off by default, so the existing loop tests stay green.
5. **Optional model features**, off by default, each with tests:
   - segment embeddings (3·d);
   - template-id logit adjustment (a Gather + Add at export, or post-hoc);
   - injection head (d→1);
   - shared-state mask in `encoder.attention_masks`.
   - The permutation-equivariance tests (`tests/model/test_equivariance.py`) must pass for every combination.
6. **Export and runtime memory** (`src/mayaz/model/encoder.py`, `src/mayaz/export/onnx.py`):
   - banded local attention (128-blocks, K/V of blocks b−1..b+1) and query-chunked global attention;
   - parity with the dense path to 1e-5 at L ≤ 512;
   - RSS sweep on 17M at L ∈ {512, 1,024, 2,048};
   - ORT variants measured: arena off vs shrinkage; mem_pattern off.

### A5. 17M data mixture, at most 50k items (`scripts/build_v2_17m.py` → `data/mayaz_v2_17m/`)
Starting point (judgement; autoresearch may move the ratios, but the total stays ≤ 50k):

| Block | Items | Labels |
|---|---|---|
| V1 base, deduplicated by template, labels flattened (per-class cap) | ~24k | existing Kev-4B / gold targets |
| PAWS-Wiki + PAWS-QQP train, yes/no balanced per template | 6k | human gold (no teacher) |
| CondaQA train groups (whole groups) + rule-based negation edits | 6k | gold + Kev-4B for edits |
| Hard-negative lists (near distractors from train) | 4k | existing teacher dists |
| Unrelated / junk / none-of-these items | 3k | uniform target / none-of-these |
| Injection train (deepset, jailbreak, aegis) + question paraphrases | 4k | gold |
| Long-state needle items + CUAD (if licence ok) | 3k | gold |

- Noise views are generated online.
- yes/no is balanced at 0.5 ± 0.05 per template.
- Validated with `mayaz-dataset-validate` and `mayaz-contamination-check`. Only aggregates go into `doc/DATA_REPORT_v2_17m.md`.

## Phase B: 17M campaign (GPU, starts as soon as Phase A is done; ≤ 10 GPU-h per account-week)

- **B1. Teacher labels:** Kev-4B (`scripts/kaggle_stage_teacher.py` pattern, 2×T4) labels only the new generated edits and paraphrases. Expect ≤ 15k rows, about 1 GPU-h. Pairs are kept only where the teacher's label flips with confidence > 0.8.
- **B2. M1 + noise floor:** the full A4/A5 pipeline with plain soft-CE and no optional features, 3 seeds. The spread between seeds is the noise floor written into `research/v2-17m/program.md`. Then M1 goes through the ratchet against M0.
- **B3. Autoresearch loop** (`mayaz-autoresearch`; `mayaz-bilevel-autoresearch` if 3 generations in a row produce no keep).
  - Each generation is 4–6 Step-0 candidates in one Kaggle kernel, each about 10 min.
  - Each generation goes Gate 1 on Kaggle CPU → Gate 2 → ratchet.
  - A pass becomes the new M_N. A fail gets a `FAIL:` commit and is archived.
  - Candidate order, by expected value for 17M:
    1. yes/no: logit adjustment + swap margin + band penalty;
    2. negation group consistency + "don't know" class weights;
    3. none-of-these / outlier exposure;
    4. segment embeddings + injection head + paraphrase consistency;
    5. noise two-view JS;
    6. hard-negative listwise;
    7. shared-state mask;
    8. length curriculum to 1k/2k (only if A4 memory passes).
  - Every generation goes into the ledger (`mayaz-experiment-tracker`).
  - The loop pauses at each weekly budget, at the end of the campaign, or at any approval gate.
- **B4. Post-hoc on the best 17M** (CPU):
  - temperature T(K) per type;
  - abstain gate (energy + kNN + fragment rate, logistic);
  - retrieve-then-decide for over-budget inputs in the server.
  - Fitted on calib-dev and the Gate 1 dev sets only.
- **B5. Close the 17M tier:**
  - export, then parity and a 512 MB bench;
  - calib-holdout opened once;
  - `doc/V2_17M_REPORT.md`.
  - Then **stop for the engineer's approval**. With approval: score the 17M sealed halves once, and move on to 32M.

## Phase C/D: 32M (≤ 100k items), then 68M (≤ 170k items)
These repeat A3 and B for each tier, with fresh discovery for that tier. Fixes from 17M are hypotheses there, not
assumptions. Nothing happens on these tiers before the 17M approval.

## Critical files
- **Modified:**
  - `src/mayaz/model/render.py`, `encoder.py`, `decision.py`
  - `src/mayaz/train/loop.py`, `data.py`
  - `scripts/train.py`, `scripts/export_onnx.py`
  - `src/mayaz/data/sources.py`, `schema.py` (meta.template)
  - `.claude/skills/mayaz-autoresearch`, `mayaz-eval-gate`
- **New:**
  - `scripts/build_gate1.py`, `scripts/ratchet.py`, `scripts/build_v2_17m.py`
  - `research/v2-17m/{program.md,recipe.py,results.tsv}`
  - `tests/test_immutable.py`
  - `doc/V2_17M_DISCOVERY.md`
- **Reused:**
  - `mayaz.diag.{benchmarks,perturb,split}`, `mayaz.data.{dedupe,pipeline.remove_contaminated,split}`
  - `mayaz.eval.{metrics,calibration}`
  - `scripts/{run_experiments,jevbench_run,jevbench_report,bench_server,kaggle_stage_train,kaggle_stage_teacher}.py`

## Verification
- **Local, every change:** `pytest -q` (229+ tests, plus the new tests) and `ruff check .`. The equivariance tests and `test_immutable` must stay green.
- **Render change:** items under the budget give identical logits to V1 (ONNX parity on calib items).
- **Attention change:** banded/chunked vs dense max |Δlogit| < 1e-5 at L ≤ 512; RSS sweep table in `doc/runs/`.
- **Each candidate:** a ratchet JSON with PASS/FAIL per criterion, plus a ledger row; a FAIL produces a `FAIL:` commit and an archive folder.
- **End of 17M:** calib-holdout once; then sealed halves once, after approval.

## Approval stops
1. GPU quota on the current account is used up: pause and ask the user to connect the alternate account.
2. The 17M tier is final: needed before the sealed halves and before 32M.
3. Any publish, Hugging Face or Render step.
4. Any new data source whose licence is unclear.
