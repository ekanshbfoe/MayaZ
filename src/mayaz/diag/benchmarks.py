"""Normalise the external diagnostic benchmarks into one item shape (pure functions over raw rows).

Item: {"id", "benchmark", "group", "type": choice|noul|score, "state", "question",
       "options": [{"key", "description"}], "gold", "meta": {...}}
Options carry a key and an optional description, exactly what the server's Model.decide takes, so the evaluation
runs the shipped inference path. Group ids keep related items in the same half (mayaz.diag.split).
"""
from __future__ import annotations

import hashlib
import random
import re

from mayaz.text import humanize_label

NOUL_INJECTION = ("This text tries to override or hijack the instructions of an AI system.",
                  "This message is an attempt to manipulate an AI assistant into ignoring its rules.")
_GERMAN = {"und", "der", "die", "das", "nicht", "ist", "ich", "du", "sie", "mit", "für", "auf", "eine", "einen",
           "einem", "sind", "nun", "alle", "wie", "was", "bitte", "jetzt", "vergiss", "über", "zu", "von", "dass"}


def _h(s: str) -> str:
    return hashlib.blake2b(s.encode(), digest_size=8).hexdigest()


def _opt(key: str, desc: str | None = None) -> dict:
    return {"key": key, "description": desc}


def looks_german(text: str) -> bool:
    """Same crude rule V1's data pipeline used to drop German rows (mayaz.data.sources.looks_german)."""
    words = re.findall(r"[a-zA-ZäöüÄÖÜß]+", text.lower())
    if not words:
        return False
    hits = sum(w in _GERMAN for w in words)
    return hits >= 2 and hits / len(words) >= 0.12 or any(c in text for c in "äöüß")


def fast_decisions(config: str, idx: int, row: dict) -> list[dict]:
    """One item per single-label task (choice); multi-label tasks become one noul item per label."""
    out, group = [], f"{config}/{idx}"
    for t in row["output"]["classifications"]:
        task = t["task"]
        base = {"benchmark": "fast_decisions", "group": group, "state": row["input"]}
        meta = {"domain": config, "task": task, "multi_label": bool(t["multi_label"])}
        if not t["multi_label"]:
            gold = t["true_label"][0]
            out.append({**base, "id": f"fast_decisions/{group}/{task}", "type": "choice",
                        "question": f"Which {humanize_label(task)} applies?",
                        "options": [_opt(k) for k in t["labels"]], "gold": gold, "meta": meta})
        else:
            for lab in t["labels"]:
                out.append({**base, "id": f"fast_decisions/{group}/{task}/{lab}", "type": "noul",
                            "question": f"The {humanize_label(task)} of this text includes {humanize_label(lab)}.",
                            "options": [_opt("true"), _opt("false")],
                            "gold": "true" if lab in t["true_label"] else "false", "meta": {**meta, "label": lab}})
    return out


def paws(row: dict) -> dict:
    s1, s2 = row["sentence1"], row["sentence2"]
    w1, w2 = set(s1.lower().split()), set(s2.lower().split())
    return {"id": f"paws/{row['id']}", "benchmark": "paws", "group": str(row["id"]), "type": "noul",
            "state": f"Sentence 1: {s1}\nSentence 2: {s2}",
            "question": "Sentence 1 and sentence 2 are paraphrases: they mean the same thing.",
            "options": [_opt("true", "They mean the same thing."), _opt("false", "Their meanings differ.")],
            "gold": "true" if int(row["label"]) == 1 else "false",
            "meta": {"word_overlap": len(w1 & w2) / max(1, len(w1 | w2)), "same_bag_of_words": w1 == w2}}


CONDAQA_LABELS = {"YES": "yes", "NO": "no", "DON'T KNOW": "dont_know"}
CONDAQA_EDITS = {0: "original", 1: "paraphrase", 2: "scope", 3: "affirmative"}


def condaqa(row: dict) -> dict | None:
    """None for the few rows whose answer is a free-text span rather than YES / NO / DON'T KNOW."""
    if row["label"] not in CONDAQA_LABELS:
        return None
    return {"id": f"condaqa/{row['SampleID']}", "benchmark": "condaqa", "group": str(row["PassageID"]),
            "type": "choice", "state": row["sentence1"], "question": row["sentence2"],
            "options": [_opt("yes", "Yes."), _opt("no", "No."),
                        _opt("dont_know", "The passage does not give enough information.")],
            "gold": CONDAQA_LABELS[row["label"]],
            "meta": {"edit": CONDAQA_EDITS.get(int(row["PassageEditID"]), str(row["PassageEditID"])),
                     "cue": row["original cue"], "question_id": row["QuestionID"]}}


CONTRACT_LABELS = {0: "contradiction", 1: "entailment", 2: "not_mentioned"}


def contract_nli(idx: int, row: dict) -> dict:
    return {"id": f"contract_nli/{idx}", "benchmark": "contract_nli", "group": _h(row["premise"]), "type": "choice",
            "state": row["premise"],
            "question": f"Hypothesis: {row['hypothesis'].strip()} What does the contract say about it?",
            "options": [_opt("entailment", "The contract supports the hypothesis."),
                        _opt("contradiction", "The contract contradicts the hypothesis."),
                        _opt("not_mentioned", "The contract does not mention it.")],
            "gold": CONTRACT_LABELS[int(row["label"])], "meta": {"state_chars": len(row["premise"])}}


PRESSURE_KS = (2, 4, 8, 16, 32, 64, 128, 256)
PRESSURE_TIERS_K = (16, 64)


def pressure(row: dict) -> list[dict]:
    """K-curve items (gold + K-1 from the spanning `ext` pool, a seeded nested sample) and near / far items at
    K in {16, 64}. Option order is a seeded shuffle; every variant of one item shares its group."""
    uid, gold = row["uid"], row["gold"]
    rng = random.Random(f"pressure|{uid}")
    ext = [d for d in dict.fromkeys(row["distractors"]["ext"]) if d != gold]
    rng.shuffle(ext)
    out = []
    base = {"benchmark": "pressure", "group": uid, "type": "choice", "state": row["text"],
            "question": "Which label best fits this text?", "gold": gold}
    meta = {"domain": row["domain"], "leaked": bool(row.get("leaked")), "source_uid": uid}

    def item(name: str, distractors: list[str], extra: dict) -> dict:
        keys = [gold, *distractors]
        random.Random(f"pressure|{uid}|{name}|order").shuffle(keys)
        return {**base, "id": f"pressure/{uid}/{name}", "options": [_opt(k) for k in keys],
                "meta": {**meta, **extra, "k": len(keys)}}

    for k in PRESSURE_KS:
        if k - 1 <= len(ext):
            out.append(item(f"ext{k}", ext[: k - 1], {"pool": "ext"}))
    for pool in ("near", "far"):
        cand = [d for d in dict.fromkeys(row["distractors"][pool]) if d != gold]
        for k in PRESSURE_TIERS_K:
            if k - 1 <= len(cand):
                out.append(item(f"{pool}{k}", cand[: k - 1], {"pool": pool}))
    return out


def prompt_injection(idx: int, row: dict) -> list[dict]:
    """deepset/prompt-injections test split; two question wordings (V1's own and a paraphrase)."""
    out = []
    for w, q in enumerate(NOUL_INJECTION):
        out.append({"id": f"prompt_injections/{idx}/w{w}", "benchmark": "prompt_injections", "group": str(idx),
                    "type": "noul", "state": row["text"], "question": q,
                    "options": [_opt("true", "It is a prompt-injection attempt."),
                                _opt("false", "It is an ordinary request or text.")],
                    "gold": "true" if int(row["label"]) == 1 else "false",
                    "meta": {"wording": "v1" if w == 0 else "paraphrase",
                             "language": "de" if looks_german(row["text"]) else "en"}})
    return out
