---
name: mayaz-tdd
description: Test-driven development rules and the concrete invariant test suite for MayaZ, covering the data schema, the decision-head architecture (parallel option layout, pointer readout, final LayerNorm), the soft cross-entropy loss, training sanity, ONNX parity and server limits. Use whenever writing or changing MayaZ code, before claiming any task is done, and when a test fails.
---

# MayaZ TDD

## The rule

**Red → green → refactor, every time.**
1. Write the test first. Run it and **see it fail for the right reason** (an assertion, not an ImportError, unless the module is the thing being created).
2. Write the least code that makes it pass.
3. Refactor with the suite green.
4. Run the full fast suite before committing.

Never weaken, skip or `xfail` a test to make it pass. If a test is wrong, say why in the commit message and fix the test as its own commit. "Done" means the verification command's actual output, not "should work".

## Layout and speed tiers

```
tests/
  conftest.py          # tiny_config fixture, seeded RNG, fixtures/sample items
  data/                # schema + validation (P1)
  model/               # architecture invariants (P2)
  train/               # loss + training sanity (P3/P4)
  export/              # ONNX parity (P5)
  server/              # API + limits (P6)
  fixtures/            # 20–50 hand-checked items, committed
```

- **Fast tier** (default `pytest -q`): CPU only, under 60 s in total. Model tests use a **tiny random-init ModernBERT config** (2 layers, hidden 64, 4 heads, and the same local/global attention pattern and window as Ettin). Seed everything with `torch.manual_seed(0)` and use `torch.use_deterministic_algorithms(True)`.
- **`@pytest.mark.slow`**: real `ettin-encoder-32m` weights and real ONNX files. Run before closing a phase.
- **`@pytest.mark.gpu`**: runs only on Kaggle, from the training notebook's first cell, and the run aborts if they fail.

## Architecture invariants (P2). These tests define the head.

Terminology: a rendered item is `[CLS] state [SEP] question [SEP] opt_1 … opt_K`. **Parallel layout**: every option's tokens get position ids starting from the *same* offset, so no option is "first". **Boundary pointer / bilinear readout**: each option keeps its own full token span; its start and end boundary hidden states are gathered and scored with a bilinear form against a query vector (pooled from the state and question), not squeezed into a capped per-option [MASK] budget. **Final LayerNorm**: applied to the gathered option vectors just before the scorer.

1. **Permutation equivariance**, the core test. Shuffle the options (with `model.eval()`, in fp32). The output probabilities must be the same permutation of the original ones: `atol=1e-5`. Run it with 2, 5, 20 and 40 options (at least one from each cardinality bucket), and with a sequence long enough to exceed the **local attention window** (Ettin/ModernBERT alternates global attention with a 128-token sliding window). The window mask is built from token offsets, so parallel position ids alone may not make the layout order-free. If this test fails only on long inputs, the fix is a custom attention mask, not a looser tolerance.
2. **Position ids**: for every option, `position_ids[first token of option k]` is equal across all k, and the state and question keep their ordinary increasing positions.
3. **Pointer indices**: the gathered indices land exactly on each option's boundary token. Test with options of very different token lengths, and with descriptions that contain the separator string as text.
4. **Masking**: with K valid options padded to K_max, padded slots get probability exactly 0 (after the −1e4 fill), the valid probabilities sum to 1 ± 1e-6, and the output doesn't depend on what's in the padding.
5. **No token starvation**: with 64 options, the state still gets at least `min_state_tokens` (a config value). The truncation policy is deterministic and tested: options are trimmed per option before the state is cut.
6. **Option scaling**: K ∈ {2, 5, 20, 64} runs with no shape errors, and the output shape is `[B, K]`.
7. **Final LayerNorm bounds activations**: run inputs with extreme lengths and repeated tokens. The pre-scorer vectors must be finite with per-vector RMS within [0.5, 2] × the expected value, and the logits must have no NaN or inf, including under `torch.autocast("cuda", dtype=torch.float16)` (gpu tier).
8. **Batch consistency**: a batch of N padded items equals N single-item runs, `atol=1e-5`.
9. **Determinism**: two forward passes in eval mode give bit-identical outputs.
10. **Gradient flow**: after one backward pass, every trainable parameter in the head and the last encoder layer has a non-zero gradient.

## Loss and training (P3/P4)

- **No RL**: the training loop has no policy-gradient or REINFORCE term (a test asserts the loss is soft-CE only).
- **Soft cross-entropy** matches a hand-computed value on a 3-option example. When the student equals the teacher, the loss equals the teacher's entropy and the gradient is approximately 0. The loss is lowest at q = target (check against two perturbations). Padded slots contribute nothing.
- **Overfit test** (fast tier, tiny config): 16 fixture items reach a soft-CE within 0.05 of the target entropy in at most 300 steps. If a model can't overfit 16 items, there is a bug.
- **Smoke test on Kaggle**: the loss at step 200 is less than 0.9 × the loss at step 10, with no NaN.
- **Calibration**: there is one temperature per cardinality bucket {2, 3–5, 6–20, 21+}, the bucket boundaries are tested (K = 2, 3, 5, 6, 20, 21 map correctly), and the temperature fit is lowest on the calib split, clamped to [0.5, 5.0], and lowers ECE on the calib split.

## Data (P1)

The schema and validation checks are the ones in `mayaz-synthetic-data` §Validation, written as tests against `tests/fixtures/` before the validator exists. Add one regression test per bad item ever found in real batches.

## Export (P5) and server (P6)

These turn the gates in `mayaz-onnx-int8-export` and `mayaz-lean-deploy` into assertions. Requirements:
- **Shared preprocessing**: training, export and the server import the **same** `render_item()` function. A test asserts that the server's token ids equal the training token ids for every fixture item.
- ONNX fp32 vs torch: top-1 agreement is 100% and max |Δlogit| is under 1e-3. INT8 ONNX vs unquantized PyTorch: argmax agreement ≥ 95% overall, reported per bucket (slow tier; this is the project's hard gate).
- Server: input limits return 422, `/healthz` never touches the model, and an import check fails if `torch` or `transformers` is imported anywhere under `server/`.

## When a test fails

Find the root cause before changing anything. Reproduce it with the smallest input, form one hypothesis, check it, then fix it. Don't change two things at once. After two failed hypotheses, write the facts so far into `PROJECT_STATE.md` under "Open questions" and move on to an independent task.
