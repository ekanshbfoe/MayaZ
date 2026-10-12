"""Seeded, rule-based input noise for the adversarial / noise suite (no model in the loop, fully reproducible).

Each function takes a text and a random.Random; the same seed always gives the same output.
"""
from __future__ import annotations

import random
import re

KEYBOARD = {c: n for c, n in zip("qwertyuiopasdfghjklzxcvbnm", [
    "wa", "qes", "wrd", "etf", "ryg", "tuh", "yij", "uok", "ipl", "ol", "qsz", "awdx", "sefc", "drgv", "fthb",
    "gyjn", "hukm", "jil", "kop", "asx", "zsdc", "xdfv", "cfgb", "vghn", "bhjm", "njk"], strict=True)}
SLANG = {
    "you": "u", "your": "ur", "you're": "ur", "are": "r", "please": "pls", "thanks": "thx", "thank you": "ty",
    "going to": "gonna", "want to": "wanna", "got to": "gotta", "i don't know": "idk", "right now": "rn",
    "before": "b4", "because": "bc", "with": "w/", "without": "w/o", "people": "ppl", "message": "msg",
    "tomorrow": "tmrw", "tonight": "tonite", "really": "rly", "something": "smth", "someone": "sm1",
    "about": "abt", "okay": "k", "ok": "k", "though": "tho", "through": "thru", "what": "wat", "probably": "prob",
    "for": "4", "to": "2", "be": "b", "see": "c", "why": "y", "great": "gr8", "later": "l8r", "anyone": "ne1",
    "information": "info", "account": "acct", "money": "cash", "problem": "prob", "is not": "aint", "am not": "aint",
    "in my opinion": "imo", "to be honest": "tbh", "by the way": "btw", "as soon as possible": "asap",
    "laughing": "lol", "oh my god": "omg", "never mind": "nvm", "let me know": "lmk", "a lot": "alot",
}
DROP_WORDS = {"a", "an", "the", "is", "are", "was", "were", "am", "be", "been", "do", "does", "did", "have",
              "has", "had", "will", "would", "to", "of"}


def typos(text: str, rate: float, rng: random.Random) -> str:
    """Corrupt `rate` of the words (length >= 3) with a swap, drop, insertion or neighbouring-key error."""
    words = text.split(" ")
    for i, w in enumerate(words):
        core = re.sub(r"[^A-Za-z]", "", w)
        if len(core) < 3 or rng.random() >= rate:
            continue
        j = rng.randrange(1, len(w) - 1) if len(w) > 2 else 0
        op = rng.choice(("swap", "drop", "insert", "key"))
        if op == "swap" and j + 1 < len(w):
            w = w[:j] + w[j + 1] + w[j] + w[j + 2:]
        elif op == "drop":
            w = w[:j] + w[j + 1:]
        elif op == "insert":
            w = w[:j] + w[j] + w[j:]
        else:
            c = w[j].lower()
            w = w[:j] + rng.choice(KEYBOARD.get(c, c)) + w[j + 1:]
        words[i] = w
    return " ".join(words)


def slang(text: str, rng: random.Random) -> str:
    """Heavy chat register: slang substitutions, all lowercase, most punctuation dropped."""
    s = text.lower()
    for k in sorted(SLANG, key=len, reverse=True):
        s = re.sub(rf"\b{re.escape(k)}\b", SLANG[k], s)
    s = re.sub(r"[.,;:!?\"()]+", lambda m: "" if rng.random() < 0.8 else m.group(0), s)
    return re.sub(r"\s+", " ", s).strip()


def broken_grammar(text: str, rng: random.Random) -> str:
    """Drop function words, strip inflection, and swap neighbouring words."""
    out = []
    for w in text.split():
        if w.lower().strip(".,!?") in DROP_WORDS and rng.random() < 0.6:
            continue
        if len(w) > 4 and rng.random() < 0.4:
            w = re.sub(r"(ing|ed|es|s)\b", "", w)
        out.append(w)
    for i in range(0, len(out) - 1, 2):
        if rng.random() < 0.25:
            out[i], out[i + 1] = out[i + 1], out[i]
    return " ".join(out)


VARIANTS = ("clean", "typo_5", "typo_15", "typo_30", "slang", "grammar", "combined")


def variant(text: str, name: str, seed: str) -> str:
    rng = random.Random(f"{seed}|{name}")
    if name == "clean":
        return text
    if name.startswith("typo_"):
        return typos(text, int(name.split("_")[1]) / 100, rng)
    if name == "slang":
        return slang(text, rng)
    if name == "grammar":
        return broken_grammar(text, rng)
    if name == "combined":
        return typos(broken_grammar(slang(text, rng), rng), 0.15, rng)
    raise ValueError(name)
