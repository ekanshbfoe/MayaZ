"""Phase 1b teacher rows (standard library only: this file is shipped to the Kaggle kernel).

Every teacher input is (state, question) rendered the way MayaZ items are, so an external training row and one of our
items look alike to the teacher. Labels are indices into TASK_KEYS[task].

Contamination: an external teacher-training row is dropped when any segment of its state (one line, its field prefix
stripped, normalised, at least MIN_SEGMENT characters) also occurs in a held-out or labelled item. Segment level, not
whole-state level, so a PAWS sentence or a BoolQ passage reused with another partner or question is caught too.
"""
from __future__ import annotations

import hashlib
import re

TASK_KEYS = {"paws": ["true", "false"], "boolq": ["true", "false"], "nli": ["entailment", "neutral", "contradiction"]}
SOURCE_TASK = {"paws": "paws", "boolq": "boolq", "wanli": "nli", "mnli": "nli"}
PAWS_Q = "Sentence 1 and sentence 2 are paraphrases: they mean the same thing."
NLI_Q = "How does the hypothesis relate to the premise?"
MNLI_LABELS = ["entailment", "neutral", "contradiction"]  # nyu-mll/multi_nli label ids 0, 1, 2 (-1: no gold)
MIN_SEGMENT = 20
_PREFIX = re.compile(r"^(premise|hypothesis|sentence [12]|user request|assistant response)\s*:\s*", re.I)


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s.lower()).strip()


def segment_keys(state: str) -> set[str]:
    keys = set()
    for line in state.split("\n"):
        seg = _norm(_PREFIX.sub("", line.strip()))
        if len(seg) >= MIN_SEGMENT:
            keys.add(hashlib.blake2b(seg.encode(), digest_size=8).hexdigest())
    return keys


def contaminated(state: str, held: set[str]) -> bool:
    return not segment_keys(state).isdisjoint(held)


def render_external(source: str, r: dict) -> dict | None:
    """One raw train-split row as {source, task, state, question, label}; None when it has no gold label."""
    task = SOURCE_TASK[source]
    if source == "paws":
        state, q, lab = f"Sentence 1: {r['sentence1']}\nSentence 2: {r['sentence2']}", PAWS_Q, \
            "true" if int(r["label"]) == 1 else "false"
    elif source == "boolq":
        q = r["question"].strip()
        q = q[0].upper() + q[1:] + ("" if q.endswith("?") else "?")
        state, lab = r["passage"], "true" if r["answer"] else "false"
    else:
        lab = r["gold"] if source == "wanli" else (MNLI_LABELS[r["label"]] if r["label"] in (0, 1, 2) else None)
        if lab is None:
            return None
        state, q = f"Premise: {r['premise']}\nHypothesis: {r['hypothesis']}", NLI_Q
    return {"source": source, "task": task, "state": state, "question": q, "label": TASK_KEYS[task].index(lab)}
