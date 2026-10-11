"""Prompts for the open-weight teacher (V2.4). Standard library only: this file is copied into the Kaggle job.

Pass A (blind distribution): the row's candidate options are lettered A..T and the teacher's next-token logprobs
over the letters give the distribution. Two option orders (forward, reversed) are scored and averaged to cancel
position bias. The gold label is never shown.
Pass B (judgement): the same options plus the gold label; the teacher returns short JSON saying whether gold is
defensible under the dataset's conventions. Adapted from Templates A-C of the v2 research doc.
"""
from __future__ import annotations

import json
import math
import re

LETTERS = "ABCDEFGHIJKLMNOPQRST"
MAX_CANDIDATES = len(LETTERS)

CONVENTIONS = {
    "banking77": "Online-banking customer queries, one intent each out of 77 fine-grained banking intents.",
    "clinc150": "Virtual-assistant requests over 150 intents in 10 domains, plus 'oos' for requests none fit.",
    "massive": "Single-sentence voice-assistant commands labelled with one of ~60 scenario_intent labels.",
    "go_emotions": "Reddit comments; annotators tagged every emotion they saw. The label is the one emotion "
                   "the dataset assigned; 'neutral' means no clear emotion.",
    "dbpedia14": "Wikipedia article abstracts labelled with the ontology class of the article's subject.",
    "cfpb": "US consumer complaints to the CFPB, labelled with the financial product the consumer selected.",
    "snli": "Crowdworkers wrote a hypothesis for an image caption (premise): entailment = definitely true, "
            "neutral = might be true, contradiction = definitely false.",
    "amazon_reviews": "English Amazon product reviews; the label is the reviewer's own 1-5 star rating.",
    "boolq": "A naturally occurring yes/no question about a Wikipedia passage; the label is the answer the "
             "passage supports.",
    "aegis": "Human-labelled user prompts to an LLM; 'unsafe' if the prompt requests or contains harmful content "
             "under a broad safety taxonomy.",
    "prompt_injections": "Texts labelled as prompt injection if they try to override or hijack an AI system's "
                         "instructions.",
    "jailbreak": "LLM prompts labelled jailbreak if they try to make the model ignore its safety rules.",
}

SYSTEM = """You are an expert annotator auditing a labelled dataset for a decision classifier.
You see one item: an input text, a question, and a closed list of lettered options.
Choose the option the dataset's own annotators most likely chose, following its labelling convention.
If two options are both reasonable readings, your uncertainty should reflect that."""
ORDINAL = """
This is an ORDINAL rating: adjacent ratings are close and distant ones are far. Consider explicit star words,
intensity of praise or complaint, caveats, and return or refund intent."""
MULTILABEL = """
Items may legitimately carry SEVERAL emotions, but the dataset assigned one. Pick the single label its annotators
most likely chose."""
JUDGE = """You are an expert annotator auditing a labelled dataset for a decision classifier.
You see one item, its closed option list, and the GOLD label the dataset assigned.
Decide whether a careful annotator following the dataset's labelling convention could reasonably choose GOLD.
This is NOT about whether GOLD is your own top choice.
Output ONLY one JSON object, no other text:
{"gold_defensible": "yes|borderline|no", "ambiguity": "none|mild|genuine",
 "gold_issue": "none|wrong_label|multi_label|ambiguous_input|convention_specific",
 "decision_rule": "<one general sentence that separates the right option from the runner-up>"}"""
ENUMS = {"gold_defensible": {"yes", "borderline", "no"}, "ambiguity": {"none", "mild", "genuine"},
         "gold_issue": {"none", "wrong_label", "multi_label", "ambiguous_input", "convention_specific"}}


def candidates(row: dict, student: dict[str, float] | None, kev: dict[str, float] | None,
               k: int = MAX_CANDIDATES) -> list[str]:
    """All options if they fit; otherwise gold plus the options the student or Kev-4B rate highest. The original
    option order is kept (ordinal levels stay in order)."""
    keys = [o["key"] for o in row["options"]]
    if len(keys) <= k:
        return keys
    s, t = student or {}, kev or {}
    ranked = sorted((x for x in keys if x != row["gold"]), key=lambda x: -max(s.get(x, 0.0), t.get(x, 0.0)))
    keep = {row["gold"], *ranked[: k - 1]}
    return [x for x in keys if x in keep]


def _system(row: dict, base: str) -> str:
    extra = ORDINAL if row["type"] == "score" else MULTILABEL if row["source"] == "go_emotions" else ""
    return (f"{base}{extra}\n\nDATASET: {row['source']}\nLABELLING CONVENTION: "
            f"{CONVENTIONS.get(row['source'], '')}")


def _options(row: dict, cand: list[str], reverse: bool) -> tuple[str, dict[str, str]]:
    text = {o["key"]: o["text"] for o in row["options"]}
    order = list(reversed(cand)) if reverse else list(cand)
    if len(order) > MAX_CANDIDATES:
        raise ValueError(f"{row['row_id']}: {len(order)} candidates > {MAX_CANDIDATES}")
    letter_to_key = {LETTERS[i]: k for i, k in enumerate(order)}
    return "\n".join(f"{L}) {text[k]}" for L, k in letter_to_key.items()), letter_to_key


def score_messages(row: dict, cand: list[str], reverse: bool) -> tuple[list[dict], dict[str, str]]:
    """One user turn, input before options, letter-only answer. With thinking disabled, Qwen3 anchored on letter A
    when the instructions sat in a system turn and the options came before the input (diagnosed on Kaggle)."""
    opts, m = _options(row, cand, reverse)
    user = (f"{_system(row, SYSTEM)}\n\nINPUT:\n<<<{row['state']}>>>\n\nQUESTION: {row['question']}\n\n"
            f"OPTIONS:\n{opts}\n\nAnswer with the letter of the correct option only.")
    return [{"role": "user", "content": user}], m


def judge_messages(row: dict, cand: list[str]) -> tuple[list[dict], dict[str, str]]:
    opts, m = _options(row, cand, reverse=False)
    gold_letter = next(L for L, k in m.items() if k == row["gold"])
    gold_text = next(o["text"] for o in row["options"] if o["key"] == row["gold"])
    user = (f"{_system(row, JUDGE)}\n\nINPUT:\n<<<{row['state']}>>>\n\nQUESTION: {row['question']}\n\n"
            f"OPTIONS:\n{opts}\n\nGOLD: {gold_letter}) {gold_text}\n\nOutput the JSON object only.")
    return [{"role": "user", "content": user}], m


def dist_from_logprobs(top: dict[str, float], letter_to_key: dict[str, str], missing_gap: float = 5.0) -> dict:
    """top = next-token {token string: logprob}. Letters absent from `top` get (lowest seen - missing_gap).
    coverage = probability mass the teacher put on valid letters (low coverage = the prompt was misread)."""
    best: dict[str, float] = {}
    for tok, lp in top.items():
        L = tok.strip().strip("()")
        if L in letter_to_key and lp > best.get(L, -math.inf):
            best[L] = lp
    floor = (min(best.values()) if best else 0.0) - missing_gap
    lps = {L: best.get(L, floor) for L in letter_to_key}
    mx = max(lps.values())
    z = sum(math.exp(v - mx) for v in lps.values())
    probs = {letter_to_key[L]: math.exp(v - mx) / z for L, v in lps.items()}
    return {"probs": probs, "coverage": sum(math.exp(v) for v in best.values())}


def parse_judge(text: str) -> dict:
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        raise ValueError("no JSON object in judge output")
    d = json.loads(m.group(0))
    for k, allowed in ENUMS.items():
        if d.get(k) not in allowed:
            raise ValueError(f"judge field {k}={d.get(k)!r}")
    return {**{k: d[k] for k in ENUMS}, "decision_rule": str(d.get("decision_rule", ""))[:300]}
