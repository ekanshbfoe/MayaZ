"""Phase 1b Qwen prompt pairs (standard library only: shipped to the Kaggle kernel).

Each item gets a standard and a negated ask that share the whole context as a prefix (item text first, the ask last),
so vLLM prefix caching computes the long context once. A "Yes" to the negated ask means "no", so
z = (z_std - z_neg) / 2 (mayaz.teachers.calibrate.negation_combine) keeps the content and cancels a constant lean.
A question item (BoolQ: ends with "?") asks whether its answer is yes / no; a statement item (HelpSteer2) asks whether
the statement holds / is false.
"""
from __future__ import annotations

SYSTEM = "You are a careful, impartial annotator. Read the text and answer with a single word: Yes or No."


def prompt_pair(item: dict) -> tuple[str, str]:
    q = item["question"].strip()
    if q.endswith("?"):
        head = f"{item['state']}\n\nQuestion: {q}\n\n"
        asks = ("Is the answer to the question yes?", "Is the answer to the question no?")
    else:
        head = f"{item['state']}\n\nStatement: {q}\n\n"
        asks = ("Does the statement hold?", "Is the statement false?")
    return tuple(f"{head}{a} Answer Yes or No." for a in asks)
