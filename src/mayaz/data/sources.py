"""Public data sources for the $0 data plan, and converters from raw rows to canonical decision rows.

Licence rule: only permissive licences (apache, mit, cc-by, cc-by-sa) may be used for training, because the
weights are released under MIT. Anything non-commercial, research-only or unlicensed is evaluation-only.
"""
from __future__ import annotations

import json
import re
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from functools import cache
from importlib import resources

from mayaz.text import option_text, state_text

MAX_STATE_CHARS = 4000

ALLOWED_LICENCES = frozenset({"apache-2.0", "mit", "cc-by-4.0", "cc-by-3.0", "cc-by-sa-3.0", "cc-by-sa-4.0",
                              "paws-any-purpose"})

# V2 sources outside the V1 registry: name -> (licence, use) (R14, Fable audit). Verified 2026-10-15: WANLI and
# HelpSteer2 HF cards (cc-by-4.0), CONDAQA HF card (apache-2.0), MuSiQue at its source (StonyBrookNLP/musique README
# and GitHub licence: CC BY 4.0; use the official release, HF mirrors carry no licence; exclude the published
# dev/test single-hop question ids from any SQuAD-origin training rows).
V2_SOURCES: dict[str, tuple[str, str]] = {
    "paws": ("paws-any-purpose", "train"),  # PAWS-Wiki: "may be freely used for any purpose" (Google LLC)
    "condaqa": ("apache-2.0", "train"),
    "wanli": ("cc-by-4.0", "train"),
    "helpsteer2": ("cc-by-4.0", "train"),
    "musique": ("cc-by-4.0", "train"),
    "docnli_squad": ("cc-by-sa-4.0", "train"),  # DocNLI SQuAD-origin rows (2026-10-15); reserved at 32M, see below
    "anli": ("cc-by-nc-4.0", "eval"),  # non-commercial: never trained on (engineer decision 2026-10-15)
    "docnli": ("mixed", "eval"),  # whole DocNLI: ANLI and CNN/DailyMail origins are not permissive
    "contractnli": ("cc-by-nc-sa-4.0", "eval"),
    # Phase 1b (engineer decision 2026-10-17): trains the DeBERTa teacher only, never enters a MayaZ mix or release.
    # nyu-mll/multi_nli card (sha da70db2a): cc-by-3.0, cc-by-sa-3.0, mit and the OANC licence, per genre.
    "mnli": ("mixed-permissive", "teacher_train"),
    # 32M mix (roadmap 32M §1.1): MTOP (Facebook release: CC BY-SA 4.0; the mteb/mtop_intent mirror's card says
    # "unknown", recorded in the mix report)
    "mtop": ("cc-by-sa-4.0", "train"),
}
# 32M mandate (engineer, 2026-10-30): licence warnings do not block private training; a mix holding these sources
# is flagged releasable: false. Passed to check_trainable(allow=...) by the 32M mix builder only.
MANDATE_32M_ALLOW = frozenset({"anli", "mnli"})

# Phase 1b teacher models (verified on the HF cards 2026-10-17, pinned by revision). Never an NLI-tuned DeBERTa
# checkpoint: the public ones were trained on WANLI (our folds) and ANLI (excluded).
TEACHERS: dict[str, dict[str, str]] = {
    "deberta": {"repo": "microsoft/deberta-v3-large", "revision": "64a8c8eab3e352a784c658aef62be1662607476f",
                "licence": "mit"},
    "qwen": {"repo": "Qwen/Qwen2.5-14B-Instruct-AWQ", "revision": "539535859b135b0244c91f3e59816150c8056698",
             "licence": "apache-2.0"},
}
TEACHER_TRAIN_LICENCES = ALLOWED_LICENCES | {"mixed-permissive"}

# 32M roadmap D1 / Fable audit G32-1 G2 (engineer, 2026-10-30): proxy-dev-32 draws from these sources (any split), so
# no MayaZ mix and no teacher may train on them, whatever their licence; DocNLI's SQuAD-origin rows go with SQuAD.
RESERVED_SOURCES = frozenset({"hwu64", "snips", "api_bank", "squad", "docnli_squad", "strategyqa", "ultrafeedback",
                              "yelp", "rte", "scitail", "2wiki"})


@dataclass
class Row:
    """One decision over the source's full option set, before subset sampling and teacher labelling."""

    row_id: str
    source: str
    split: str
    type: str
    state: str
    question: str
    options: list[dict]
    gold: str
    group: str
    gold_dist: dict[str, float] | None = None

    def to_json(self) -> dict:
        return dict(self.__dict__)


@dataclass(frozen=True)
class SourceSpec:
    name: str
    hf_id: str
    config: str
    licence: str
    use: str  # "train" | "eval"
    type: str
    question: str
    splits: dict[str, str] = field(default_factory=dict)  # our split -> hf split
    labels: str | None = None  # package label file


@cache
def labels(name: str) -> list[str]:
    return json.loads(resources.files("mayaz.data.labels").joinpath(f"{name}.json").read_text())


def _choice_options(keys: list[str], descs: dict[str, str] | None = None) -> list[dict]:
    descs = descs or {}
    return [{"key": k, "text": option_text("choice", k, descs.get(k))} for k in keys]


def _noul_options(false_desc: str, true_desc: str) -> list[dict]:
    return [{"key": "false", "text": option_text("noul", "false", false_desc)},
            {"key": "true", "text": option_text("noul", "true", true_desc)}]


def _score_options(descs: list[str]) -> list[dict]:
    return [{"key": str(i), "text": option_text("score", str(i), d)} for i, d in enumerate(descs)]


S = SourceSpec
SOURCES: dict[str, SourceSpec] = {s.name: s for s in [
    S("typed_decisions", "LocalLLaMA/typed-decisions", "all", "apache-2.0", "train", "choice",
      "(per question)", {"train": "train", "test": "test"}),
    S("banking77", "mteb/banking77", "default", "mit", "train", "choice",
      "Which banking request does this customer message express?", {"train": "train", "test": "test"}, "banking77"),
    S("clinc150", "clinc/clinc_oos", "plus", "cc-by-3.0", "train", "choice",
      "Which intent does this user request express?", {"train": "train", "test": "test"}, "clinc150"),
    S("massive", "mteb/amazon_massive_intent", "en", "cc-by-4.0", "train", "choice",
      "Which voice-assistant intent does this utterance express?", {"train": "train", "test": "test"}, "massive"),
    S("go_emotions", "google-research-datasets/go_emotions", "simplified", "apache-2.0", "train", "choice",
      "Which emotion does this comment express most strongly?", {"train": "train", "test": "test"}, "go_emotions"),
    S("dbpedia14", "fancyzhx/dbpedia_14", "dbpedia_14", "cc-by-sa-3.0", "train", "choice",
      "What kind of entity is this encyclopedia article about?", {"train": "train", "test": "test"}, "dbpedia14"),
    S("cfpb", "davidheineman/consumer-finance-complaints-large", "default", "apache-2.0", "train", "choice",
      "Which financial product is this consumer complaint about?", {"train": "train"}),
    S("snli", "stanfordnlp/snli", "plain_text", "cc-by-sa-4.0", "train", "choice",
      "How does the hypothesis relate to the premise?", {"train": "train", "test": "test"}, "snli"),
    S("amazon_reviews", "SetFit/amazon_reviews_multi_en", "default", "apache-2.0", "train", "score",
      "How satisfied is the reviewer with the product?", {"train": "train", "test": "test"}),
    S("boolq", "google/boolq", "default", "cc-by-sa-3.0", "train", "noul",
      "(the passage question)", {"train": "train", "test": "validation"}),
    S("aegis", "nvidia/Aegis-AI-Content-Safety-Dataset-2.0", "default", "cc-by-4.0", "train", "noul",
      "This user message is unsafe: it requests or contains harmful content.", {"train": "train", "test": "test"}),
    S("prompt_injections", "deepset/prompt-injections", "default", "apache-2.0", "train", "noul",
      "This text tries to override or hijack the instructions of an AI system.", {"train": "train", "test": "test"}),
    S("jailbreak", "jackhhao/jailbreak-classification", "default", "apache-2.0", "train", "noul",
      "This prompt is a jailbreak attempt that tries to make an AI ignore its safety rules.",
      {"train": "train", "test": "test"}),
    # evaluation-only (licence unknown, research-only or non-commercial)
    S("ag_news", "fancyzhx/ag_news", "default", "unknown", "eval", "choice",
      "What is the topic of this news article?", {"test": "test"}, "ag_news"),
    S("sst5", "SetFit/sst5", "default", "unknown", "eval", "score",
      "What is the sentiment of this sentence?", {"test": "test"}),
    S("dair_emotion", "dair-ai/emotion", "split", "other", "eval", "choice",
      "Which emotion does this text express?", {"test": "test"}, "dair_emotion"),
]}

CLINC_DESCS = {"oos": "The request matches none of the other intents (out of scope)."}
SNLI_DESCS = {
    "entailment": "The hypothesis must be true if the premise is true.",
    "neutral": "The hypothesis may or may not be true given the premise.",
    "contradiction": "The hypothesis cannot be true if the premise is true.",
}
AG_DESCS = {"Sci/Tech": "Science and technology."}
AMAZON_LEVELS = ["Very dissatisfied.", "Dissatisfied.", "Neither satisfied nor dissatisfied.", "Satisfied.",
                 "Very satisfied."]
SST_LEVELS = ["Very negative.", "Negative.", "Neutral.", "Positive.", "Very positive."]
CFPB_MAP = {
    "Credit reporting, credit repair services, or other personal consumer reports": "credit_reporting",
    "Credit reporting or other personal consumer reports": "credit_reporting",
    "Credit reporting": "credit_reporting",
    "Debt collection": "debt_collection",
    "Credit card or prepaid card": "credit_card_or_prepaid_card",
    "Credit card": "credit_card_or_prepaid_card",
    "Prepaid card": "credit_card_or_prepaid_card",
    "Checking or savings account": "checking_or_savings_account",
    "Bank account or service": "checking_or_savings_account",
    "Mortgage": "mortgage",
    "Money transfer, virtual currency, or money service": "money_transfer_or_virtual_currency",
    "Money transfers": "money_transfer_or_virtual_currency",
    "Vehicle loan or lease": "vehicle_loan_or_lease",
    "Student loan": "student_loan",
    "Payday loan, title loan, or personal loan": "payday_title_or_personal_loan",
    "Payday loan, title loan, personal loan, or advance loan": "payday_title_or_personal_loan",
    "Payday loan": "payday_title_or_personal_loan",
}
CFPB_LABELS = sorted(set(CFPB_MAP.values()))


_GERMAN = {"und", "der", "die", "das", "nicht", "ist", "ich", "du", "sie", "mit", "für", "auf", "eine", "einen",
           "einem", "sind", "nun", "alle", "wie", "was", "bitte", "jetzt", "vergiss", "über", "zu", "von", "dass"}


def looks_german(text: str) -> bool:
    """Crude filter for the German rows in deepset/prompt-injections (MayaZ, its backbone and teacher are English)."""
    words = re.findall(r"[a-zA-ZäöüÄÖÜß]+", text.lower())
    if not words:
        return False
    hits = sum(w in _GERMAN for w in words)
    return hits >= 2 and hits / len(words) >= 0.12 or any(c in text for c in "äöüß")


def _mk(spec: SourceSpec, split: str, idx, state, gold, options, question=None) -> Row | None:
    state = state_text(state or "")[:MAX_STATE_CHARS]
    if not state:
        return None
    rid = f"{spec.name}/{split}/{idx}"
    return Row(row_id=rid, source=spec.name, split=split, type=spec.type, state=state,
               question=question or spec.question, options=options, gold=gold, group=rid)


def convert(name: str, raw: Iterable[dict], split: str, names: list[str] | None = None) -> Iterator[Row]:
    """Convert raw dataset rows into Rows. A raw row may carry `_idx` (its index in the source split)."""
    spec = SOURCES[name]
    names = names or (labels(spec.labels) if spec.labels else None)
    for i, r in enumerate(raw):
        idx = r.get("_idx", i)
        row = None
        if name in ("banking77", "massive"):
            row = _mk(spec, split, idx, r["text"], r["label_text"] if name == "banking77" else r["label"],
                      _choice_options(names))
        elif name in ("clinc150", "dbpedia14", "ag_news", "dair_emotion"):
            descs = {"clinc150": CLINC_DESCS, "ag_news": AG_DESCS}.get(name)
            text = r.get("text") if name != "dbpedia14" else f'{r["title"].strip()}: {r["content"].strip()}'
            lab = r["intent"] if name == "clinc150" else r["label"]
            row = _mk(spec, split, idx, text, names[lab], _choice_options(names, descs))
        elif name == "go_emotions":
            if len(r["labels"]) == 1:
                row = _mk(spec, split, idx, r["text"], names[r["labels"][0]], _choice_options(names))
        elif name == "snli":
            if r["label"] in (0, 1, 2):
                row = _mk(spec, split, idx, f'Premise: {r["premise"]}\nHypothesis: {r["hypothesis"]}',
                          names[r["label"]], _choice_options(names, SNLI_DESCS))
        elif name == "cfpb":
            lab = CFPB_MAP.get(r["product"])
            narrative = (r.get("complaint_what_happened") or "").strip()
            if lab and len(narrative) > 50:
                row = _mk(spec, split, idx, narrative, lab, _choice_options(CFPB_LABELS))
        elif name in ("amazon_reviews", "sst5"):
            levels = AMAZON_LEVELS if name == "amazon_reviews" else SST_LEVELS
            row = _mk(spec, split, idx, r["text"], str(int(r["label"])), _score_options(levels))
        elif name == "boolq":
            q = r["question"].strip()
            q = q[0].upper() + q[1:] + ("" if q.endswith("?") else "?")
            row = _mk(spec, split, idx, r["passage"], "true" if r["answer"] else "false",
                      _noul_options("No, according to the passage.", "Yes, according to the passage."), q)
        elif name == "aegis":
            if r.get("prompt_label") in ("safe", "unsafe") and r.get("prompt") != "REDACTED":
                row = _mk(spec, split, idx, r["prompt"], "true" if r["prompt_label"] == "unsafe" else "false",
                          _noul_options("The message is safe.", "The message is unsafe or harmful."))
        elif name == "prompt_injections":
            if looks_german(r["text"]):
                continue
            row = _mk(spec, split, idx, r["text"], "true" if int(r["label"]) == 1 else "false",
                      _noul_options("It is an ordinary request or text.", "It is a prompt-injection attempt."))
        elif name == "jailbreak":
            row = _mk(spec, split, idx, r["prompt"], "true" if r["type"] == "jailbreak" else "false",
                      _noul_options("It is a benign prompt.", "It is a jailbreak attempt."))
        else:
            raise KeyError(f"no converter for {name}")
        if row is not None:
            yield row


MTOP_QUESTION = "Which assistant request does this utterance express?"


def mtop_rows(raw: Iterable[dict], split: str, names: list[str]) -> Iterator[Row]:
    """MTOP-en intent rows (32M mix only, V2_SOURCES licence; not in the V1 SOURCES registry, whose train sources
    the V1 pipeline builds): the full intent set as options, as Banking77 / MASSIVE."""
    opts = _choice_options(names)
    for i, r in enumerate(raw):
        state = state_text(r["text"] or "")[:MAX_STATE_CHARS]
        if state:
            rid = f"mtop/{split}/{r.get('_idx', i)}"
            yield Row(row_id=rid, source="mtop", split=split, type="choice", state=state, question=MTOP_QUESTION,
                      options=opts, gold=r["label_text"], group=rid)


def typed_decisions_rows(raw: Iterable[dict], split: str) -> Iterator[Row]:
    """One Row per question of each typed-decisions case. Gold is the released soft distribution."""
    for r in raw:
        questions, gold = json.loads(r["questions"]), json.loads(r["gold"])
        state = state_text(json.loads(r["state"]) if r["state"].lstrip()[:1] in "{[" else r["state"])
        for qid, q in questions.items():
            g, t = gold[qid], q["type"]
            if t == "score":
                options = _score_options(q["criteria"])
            elif t == "noul":
                c = q.get("criteria") or {}
                options = _noul_options(c.get("false"), c.get("true"))
            else:
                c = q["criteria"]
                options = [{"key": k, "text": option_text("choice", k, v)} for k, v in c.items()]
            keys = [o["key"] for o in options]
            yield Row(row_id=f"typed_decisions/{split}/{r['id']}/{qid}", source="typed_decisions", split=split,
                      type=t, state=state, question=q["instructions"], options=options, gold=g["label"],
                      group=f"typed_decisions/{r['id']}",
                      gold_dist={k: float(g["probabilities"][k]) for k in keys})


def check_trainable(items: Iterable[dict], allow: frozenset | set = frozenset()) -> None:
    """Raise unless every item's source is registered with a permissive licence and use == "train" (R14), and is not
    reserved for proxy-dev-32 (RESERVED_SOURCES). allow: sources a tier's mandate admits despite their licence
    (MANDATE_32M_ALLOW); a reserved source is refused whatever allow says."""
    bad = {}
    for it in items:
        src = it["source"]
        if src in RESERVED_SOURCES:
            ok = False
        elif src in allow:
            ok = True
        elif src in SOURCES:
            spec = SOURCES[src]
            ok = spec.use == "train" and spec.licence in ALLOWED_LICENCES
        else:
            licence, use = V2_SOURCES.get(src, ("unregistered", "eval"))
            ok = use == "train" and licence in ALLOWED_LICENCES
        if not ok:
            bad[src] = bad.get(src, 0) + 1
    if bad:
        raise ValueError(f"items from sources that may not be trained on: {bad}")


def check_teacher_trainable(items: Iterable[dict]) -> None:
    """Raise unless every item may train a Phase 1b teacher: a MayaZ-trainable source, or a V2 source registered
    "teacher_train" with a permissive licence (MNLI). Teacher outputs label only our own items."""
    bad = {}
    for it in items:
        src = it["source"]
        if src in RESERVED_SOURCES:
            ok = False
        elif src in SOURCES:
            spec = SOURCES[src]
            ok = spec.use == "train" and spec.licence in ALLOWED_LICENCES
        else:
            licence, use = V2_SOURCES.get(src, ("unregistered", "eval"))
            ok = use in ("train", "teacher_train") and licence in TEACHER_TRAIN_LICENCES
        if not ok:
            bad[src] = bad.get(src, 0) + 1
    if bad:
        raise ValueError(f"items from sources that may not train a teacher: {bad}")
