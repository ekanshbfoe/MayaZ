"""Contrastive minimal pairs (V2.6): seeds, generation prompts (Template D of the v2 research doc), parsing, items.

Seeds are clean training rows (not Cleanlab-flagged, out-of-fold student correct) whose gold label sits in one of
the source's most confused (gold -> predicted) pairs from the out-of-fold run. Calib and test rows are never seeds.
Generated texts are later labelled blind by a different model family (mayaz.gen.filter.verified).
"""
from __future__ import annotations

import json
import re
from collections import defaultdict

import numpy as np

from mayaz.clean.label_issues import confusion_pairs
from mayaz.data.arbitrate import enforce_margin
from mayaz.data.items import derive_items
from mayaz.data.sources import Row

# short-text sources where the confusions live; cfpb complaints and boolq passages are too long to rewrite well
GEN_SOURCES = {"banking77", "clinc150", "massive", "go_emotions", "amazon_reviews", "snli", "aegis",
               "prompt_injections"}
TOP_PAIRS_RICH = 50  # the 50 most confused pairs overall get 10 variants per seed, the rest 6
SHOWN = "ABCDEFGH"
PERSONAS = ["Write like a typical customer or user: plain, everyday wording.",
            "Write tersely: short fragments, minimal punctuation.",
            "Write verbosely: extra context, longer sentences."]
SYSTEM = """You create minimal contrastive edits that teach a small classifier a decision rule.
Given a TRAINING item, its verified label, and a confusable label, write variants:
 - LABEL-FLIP edits: change as few words as possible so the correct label becomes the CONFUSABLE label;
 - LABEL-PRESERVING paraphrases that keep the label but change surface form (length, register, word order);
 - HARD NEGATIVES: same topic and lexical overlap, but a different correct label from the OPTIONS.
Constraints: same domain, style and format as the seed (keep any "Premise:"/"Hypothesis:" lines); no named
entities from the seed; vary length by up to 40%; each variant self-contained.
Output ONLY a JSON list:
[{"text": "...", "intended_label": "<option letter>", "edit_type": "flip|keep|hard", "edit_summary": "<=12 words"}]"""


def select_seeds(recs: list[dict], n_seeds: int = 1500, top_pairs: int = 20) -> list[dict]:
    pairs = [(s, g, c, n) for s, ps in confusion_pairs(recs, top_pairs).items() if s in GEN_SOURCES
             for (g, c), n in ps]
    pairs.sort(key=lambda x: (-x[3], x[0], x[1], x[2]))
    rich = {(s, g, c) for s, g, c, _ in pairs[:TOP_PAIRS_RICH]}
    total = sum(n for *_, n in pairs) or 1
    clean = defaultdict(list)
    for r in recs:
        if r["source"] in GEN_SOURCES and not r["issue"] and r["pred_top"] == r["gold"]:
            clean[(r["source"], r["gold"])].append(r)
    for v in clean.values():
        v.sort(key=lambda r: (-r["quality"], r["row_id"]))
    used, seeds = set(), []
    for s, g, c, n in pairs:
        want = max(1, round(n_seeds * n / total))
        for r in clean[(s, g)]:
            if want == 0:
                break
            if r["row_id"] not in used:
                used.add(r["row_id"])
                seeds.append({**r, "confusable": c, "n_variants": 10 if (s, g, c) in rich else 6})
                want -= 1
    return seeds[:n_seeds]


def generation_messages(probe: dict, confusable: str, rule: str, n_flip: int, n_keep: int, n_hard: int,
                        persona: int) -> tuple[list[dict], dict[str, str]]:
    text = {o["key"]: o["text"] for o in probe["options"]}
    shown = [probe["gold"], confusable] + [k for k in text if k not in (probe["gold"], confusable)]
    letters = {SHOWN[i]: k for i, k in enumerate(shown[: len(SHOWN)])}
    inv = {k: L for L, k in letters.items()}
    opts = "\n".join(f"{L}) {text[k]}" for L, k in letters.items())
    user = (f"{PERSONAS[persona % len(PERSONAS)]}\nWrite {n_flip} flip, {n_keep} keep and {n_hard} hard variants.\n\n"
            f"QUESTION: {probe['question']}\nOPTIONS:\n{opts}\n\nSEED: <<<{probe['state']}>>>\n"
            f"LABEL: {inv[probe['gold']]}) {text[probe['gold']]}\nCONFUSABLE: {inv[confusable]}) {text[confusable]}\n"
            f"RULE: {rule or '(none given)'}")
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}], letters


def parse_generation(raw: str, letters: dict[str, str]) -> list[dict]:
    m = re.search(r"\[.*\]", raw, re.S)
    if not m:
        return []
    try:
        xs = json.loads(m.group(0))
    except json.JSONDecodeError:
        return []
    out = []
    for x in xs if isinstance(xs, list) else []:
        if not isinstance(x, dict):
            continue
        t, lab = str(x.get("text", "")).strip(), str(x.get("intended_label", "")).strip().strip("()")
        if t and len(t) <= 3000 and lab in letters:
            kind = x.get("edit_type") if x.get("edit_type") in ("flip", "keep", "hard") else "keep"
            out.append({"text": t, "intended": letters[lab], "edit_type": kind})
    return out


def to_item(probe: dict, variant: dict, dist: dict[str, float], idx: int, model: str, seed: int = 0) -> dict:
    """One training item for a verified variant: v1's bucket/subset sampler over the probe's options, the
    verifier's calibrated distribution as target, intended label forced to argmax with the margin floor."""
    keys = [o["key"] for o in probe["options"]]
    p = np.array([max(dist.get(k, 0.0), 1e-6) for k in keys])
    p = enforce_margin(p / p.sum(), keys.index(variant["intended"]))
    seed_row = probe["meta"]["row_id"]
    row = Row(row_id=f"gen/{seed_row}/{idx}", source=probe["source"], split="train", type=probe["type"],
              state=variant["text"], question=probe["question"], options=probe["options"], gold=variant["intended"],
              group=probe["group"])
    it = derive_items(row, dict(zip(keys, p.tolist(), strict=True)), "generated", False, n_items=1, seed=seed)[0]
    k = [o["key"] for o in it["options"]]
    t = enforce_margin(np.array([it["target"][x] for x in k]), k.index(it["gold"]))
    it["target"] = dict(zip(k, t.tolist(), strict=True))
    it["meta"]["gen"] = {"seed_row": seed_row, "edit_type": variant["edit_type"], "model": model}
    return it
