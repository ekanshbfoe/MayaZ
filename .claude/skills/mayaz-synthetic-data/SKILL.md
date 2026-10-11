---
name: mayaz-synthetic-data
description: Generate the MayaZ distillation dataset — tens of thousands of JSON decision items with hard-negative options and soft teacher probability distributions — using the Anthropic Message Batches API with structured outputs. Use when creating, extending, validating, or re-labelling MayaZ training data, or when estimating the cost of a generation run.
---

# MayaZ synthetic data pipeline

Builds the training set for the MayaZ decision model (ettin-encoder-32m with a Laya-style option-scoring head, trained with soft cross-entropy). Each item is one decision: a state, a question, 2–64 options, and a **soft target distribution** over those options. The mix covers both *balanced selections* (genuinely close options, high-entropy targets) and *mined hard negatives* (one best option, plus decoys that differ from it by a single detail).

## Ground rules

- **Every batch costs real money.** Estimate the cost (see below) and get the user's explicit go-ahead before submitting anything larger than a 100-request pilot.
- Use the official `anthropic` Python SDK. Never use raw HTTP or an OpenAI-compatible shim.
- Model: `claude-opus-5-5` unless the user names another one. Never switch to a cheaper model on your own; present the cost difference and let the user decide.
- Opus 5.5 always thinks. Do not send `thinking: {type: "disabled"}` or `budget_tokens`, because both return a 400. Set `output_config.effort` explicitly (`medium` for generation, `high` for labelling), since the default changed to `medium`.
- No assistant prefill, which returns a 400. Get JSON through `output_config.format` (structured outputs).

## Item schema (one JSONL line per item)

```json
{
  "id": "gen-000123-04",
  "type": "choice",
  "state": "context the model sees (conversation, record, ticket...)",
  "question": "what decision is being made",
  "options": [{"key": "A", "desc": "..."}, {"key": "B", "desc": "..."}],
  "hard_negatives": ["B"],
  "target": {"A": 0.82, "B": 0.15, "C": 0.03},
  "gold": "A",
  "meta": {"domain": "...", "difficulty": "hard", "n_options": 3, "seed_cell": "..."}
}
```

`type` is one of `choice | score | noul`, matching the Laya head types. For `noul`, use neutral keys (`A`/`B`) instead of `true`/`false`, because Laya issue #156 showed a label-word bias.

## Pipeline: generate, then label (two separate stages)

Do **not** ask one call to invent an item and also give its probabilities. Probabilities that a model states about its own item come out over-confident and correlated with how it phrased the item. Split the work:

1. **Seed matrix (local, free).** Enumerate cells of `domain × type × cardinality bucket {2, 3–5, 6–20, 21+} × difficulty × target style {balanced, hard-negative}`. Every cardinality bucket needs enough items (aim for ≥ 2,000 in each) both to train on and to fit its own calibration temperature. 21+ items go up to 64 options. Each request gets one cell, carried in its `custom_id`, e.g. `gen-<cell-hash>-<n>`.
2. **Generate (Batch 1).** Each request asks for around 10 items for its cell, so 50k items is about 5k requests. Instructions for each item:
   - Exactly one best option, plus at least one **hard negative**: an option that is plausible and differs from the best one by a single decisive detail in the state (a wrong entity, a negation, an out-of-date fact, the right action at the wrong time). List the hard negatives' keys.
   - Shuffle option order. Do not let the best option be the longest or most specific one by default.
3. **Label (Batch 2).** Send each item **without** its gold answer and hard-negative markers to a fresh request. Ask for a probability for every option key, reflecting real ambiguity. Optionally run K=3 independent labelling requests per item and average them, which gives better-calibrated soft targets at K× the labelling cost.
4. **Post-process (local).** Normalise each distribution, floor it at ε=1e-3, then renormalise. Set `gold = argmax(target)`. Drop items where the labeller's argmax disagrees with the generator's intended answer, or route them to a "disputed" file for review. A high disagreement rate means the prompts need fixing.

## Batch API mechanics

```python
import anthropic
from anthropic.types.message_create_params import MessageCreateParamsNonStreaming
from anthropic.types.messages.batch_create_params import Request

client = anthropic.Anthropic()

SYSTEM = [{"type": "text", "text": GENERATOR_INSTRUCTIONS,  # long, stable, identical across requests
           "cache_control": {"type": "ephemeral"}}]

def gen_request(cell, n):
    return Request(
        custom_id=f"gen-{cell.id}-{n}",
        params=MessageCreateParamsNonStreaming(
            model="claude-opus-5-5",
            max_tokens=16000,
            system=SYSTEM,
            output_config={"effort": "medium", "format": {"type": "json_schema", "schema": ITEMS_SCHEMA}},
            messages=[{"role": "user", "content": cell.prompt()}],
        ),
    )

batch = client.messages.batches.create(requests=[gen_request(c, n) for c, n in plan])
```

- One batch holds at most 100,000 requests or 256 MB. Most batches finish within an hour, and the hard limit is 24 h. Results are kept for 29 days.
- Poll `client.messages.batches.retrieve(id).processing_status` until it is `"ended"`, sleeping 60 s between checks.
- Stream `client.messages.batches.results(id)`. **Results arrive in any order**, so key them by `custom_id`, never by position.
- Write every raw result to `data/raw/<batch_id>.jsonl` before parsing, so a parsing bug never means paying again.
- Result types: `succeeded`, plus `errored` (resubmit server errors, fix and resubmit `invalid_request`), `expired` (resubmit) and `canceled`.
- Check `stop_reason` before parsing. Skip `max_tokens` (truncated) and `refusal` results and log them. For `refusal`, read `stop_details.category`.
- `ITEMS_SCHEMA` must set `additionalProperties: false` and list every key under `required`. Keep the schema simple and enforce numeric ranges, option counts and probability sums in local validation, not in the schema.
- Keep everything that is the same across requests at the front of the prompt (system instructions, few-shot examples) and put the per-cell text last, so prompt caching applies.

## Cost estimate (show this before any full run)

```
cost ≈ 0.5 × (requests × (uncached_in × $in + out × $out)) / 1e6      # 0.5 = batch discount
```

Opus 5.5 costs $4 per million input tokens and $20 per million output tokens; cached input costs $0.20 per million. Thinking tokens are billed as output. **Do not guess `out`.** Run a 100-request pilot, read `usage.output_tokens` from the results, and extrapolate. Report generation and labelling costs separately, and the K-sample labelling multiplier.

## Validation gate (must pass before data goes to Kaggle)

Write `scripts/validate_data.py` to check:

- The JSON parses and every required key is present.
- `set(target) == {o.key for o in options}`, `abs(sum(target) - 1) < 1e-3`, and every probability is greater than 0.
- `2 <= len(options) <= 64`, `hard_negatives ⊆ option keys`, and `gold not in hard_negatives`.
- **Deduplication:** exact duplicates (by hashing normalised state+question) and near duplicates (MinHash/Jaccard over 5-gram shingles, at a 0.85 threshold). Dedupe **across** splits as well as within them.
- **Distribution report:** counts per type, cardinality bucket, target style, domain and difficulty; a histogram of target entropy (if nearly every item is one-hot, the labelling isn't producing soft targets); position of gold within the options (it should be roughly uniform); and the rate at which the gold option is the longest one.
- Token length of each rendered item under the ettin tokenizer, compared with the training `max_len` and `head_max_len`. Report how many items would be truncated.

## Splits

Split by `seed_cell`, not by item, so near-identical items cannot leak across splits: train 90%, calibration 5% (used only to fit the per-cardinality-bucket temperatures after training, so each bucket needs ≥ 100 calib items), test 5%. If real production samples exist, the test set should be real data, not synthetic.

## Output

`data/mayaz_v<N>/{train,calib,test}.jsonl` plus `data/mayaz_v<N>/REPORT.md` containing counts, cost, batch IDs, model, prompt hashes and the validation summary. Upload with the Kaggle MCP (`upload_dataset_file`) as a **private** dataset.
