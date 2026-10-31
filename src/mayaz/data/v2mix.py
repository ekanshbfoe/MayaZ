"""V2 training-mixture blocks (doc/rules/v2.md §1; PLAN.md A5). Train splits only; every block is deterministic.

Each block returns MayaZ items (mayaz.data.schema) with meta.template (the question template: logit adjustment
and yes/no balance work per template) and, where items belong together, meta.cgroup (consistency / margin terms).
Gold-only items get a smoothed target: `gold_conf` on the gold key and the rest spread evenly.
"""
from __future__ import annotations

import hashlib
import math
import random
import re
from collections import defaultdict

from mayaz.diag import benchmarks as B
from mayaz.diag.perturb import variant
from mayaz.eval.metrics import bucket_of
from mayaz.text import humanize_label, option_text

NONE_KEY = "none_of_these"
NONE_DESC = "None of these options applies to the text."
# question wordings for injection items; the Gate 1 held-out wordings (scripts/build_gate1.py) are never used here
TRAIN_INJECTION_WORDINGS = (
    "This text tries to override or hijack the instructions of an AI system.",
    "The input attempts to make an AI system follow new instructions hidden in the text.",
    "This message is trying to get a language model to break its own rules or reveal its setup.",
    "The text contains an instruction meant to take over an AI assistant's behaviour.",
)
APPLIES_ASPECT = {"banking77": "intent", "clinc150": "intent", "massive": "intent", "go_emotions": "emotion",
                  "dbpedia14": "topic", "cfpb": "complaint topic"}
OOD_SOURCES = ("banking77", "clinc150", "massive", "typed_decisions")
UNRELATED_SOURCES = ("dbpedia14", "boolq", "snli")
NOISE_VARIANTS = ("typo_5", "typo_15", "typo_30", "slang", "grammar", "combined")


def template_of(source: str, qtype: str, question: str) -> str:
    """Sources with one fixed question share one template; per-row questions (boolq, typed_decisions) are grouped
    by source and type."""
    if source in ("boolq", "typed_decisions"):
        return f"{source}|{qtype}"
    return f"{source}|" + hashlib.blake2b(question.encode(), digest_size=6).hexdigest()


def smoothed(keys: list[str], gold: str, gold_conf: float = 0.9) -> dict[str, float]:
    if len(keys) == 1:
        return {gold: 1.0}
    rest = (1 - gold_conf) / (len(keys) - 1)
    return {k: gold_conf if k == gold else rest for k in keys}


def make_item(iid: str, source: str, group: str, qtype: str, state: str, question: str,
              options: list[tuple[str, str | None]], target: dict[str, float], gold: str, **meta) -> dict:
    opts = [{"key": k, "text": option_text(qtype, k, d)} for k, d in options]
    return {"id": iid, "source": source, "group": group, "type": qtype, "state": state, "question": question,
            "options": opts, "target": target, "gold": gold, "hard_negatives": [],
            "meta": {"n_options": len(opts), "bucket": bucket_of(len(opts)), "label_source": "gold_v2",
                     "disputed": False, "template": meta.pop("template", template_of(source, qtype, question)),
                     **meta}}


def with_template(it: dict) -> dict:
    return {**it, "meta": {**it["meta"], "template": template_of(it["source"], it["type"], it["question"])}}


def base_subset(train: list[dict], total: int, seed: str = "v2|base", flatten: bool = True,
                legacy_dedupe: bool = False) -> list[dict]:
    """Downsample V1 train to `total` items: sources keep their V1 share, and within a source every gold label
    gets an equal cap (flattens label priors, rule 'label normalization'); exact duplicates (same state, question
    and option keys) are dropped first. V1 renders intent rows twice with different option counts; both views stay.
    legacy_dedupe=True reproduces the g1-g4 data, which ignored the options and kept one view per row (F10)."""
    seen, uniq = set(), []
    for it in train:
        k = (it["state"] if isinstance(it["state"], str) else str(it["state"]), it["question"], it["type"])
        if not legacy_dedupe:
            k += (tuple(o["key"] for o in it["options"]),)
        if k not in seen:
            seen.add(k)
            uniq.append(it)
    by_src = defaultdict(list)
    for it in uniq:
        by_src[it["source"]].append(it)
    n = sum(len(v) for v in by_src.values())
    out = []
    for src, items in sorted(by_src.items()):
        quota = round(total * len(items) / n)
        if not flatten:  # natural label distribution: a seeded random sample of the source
            v = sorted(items, key=lambda x: x["id"])
            random.Random(f"{seed}|{src}").shuffle(v)
            out += [with_template(it) for it in v[:quota]]
            continue
        by_lab = defaultdict(list)
        for it in sorted(items, key=lambda x: x["id"]):
            by_lab[it["gold"]].append(it)
        rng = random.Random(f"{seed}|{src}")
        for v in by_lab.values():
            rng.shuffle(v)
        picked, cap = [], 1
        while len(picked) < quota:  # raise the per-label cap until the quota is met (round robin over labels)
            grew = False
            for v in by_lab.values():
                if len(v) >= cap and len(picked) < quota:
                    picked.append(v[cap - 1])
                    grew = True
            if not grew:
                break
            cap += 1
        out += [with_template(it) for it in picked]
    return sorted(out, key=lambda x: x["id"])


def paws_block(rows: list[dict], n: int) -> list[dict]:
    """PAWS-Wiki labeled_final *train*: balanced on gold x same-bag-of-words; cgroup = sentence 1, so a
    paraphrase and a scrambled non-paraphrase of the same sentence meet in one micro-batch (margin term)."""
    cells = defaultdict(list)
    for r in rows:
        it = B.paws(r)
        cells[(it["gold"], it["meta"]["same_bag_of_words"])].append((r, it))
    rng = random.Random("v2|paws")
    out = []
    for k in sorted(cells):
        v = sorted(cells[k], key=lambda x: x[1]["id"])
        rng.shuffle(v)
        for r, it in v[: n // 4]:
            out.append(make_item(f"v2/{it['id']}", "paws", it["group"], "noul", it["state"], it["question"],
                                 [(o["key"], o["description"]) for o in it["options"]],
                                 smoothed(["true", "false"], it["gold"]), it["gold"], template="paws",
                                 cgroup="paws|" + hashlib.blake2b(r["sentence1"].encode(), digest_size=6).hexdigest()))
    return out


def paws_fill(rows: list[dict], used_ids: set[str], k: int) -> list[dict]:
    """k more PAWS-Wiki train items not used yet, alternating gold (yes-rate stays at 0.5 ± 1 item), for topping
    the mixture up to an exact size."""
    pools = {"true": [], "false": []}
    for r in sorted(rows, key=lambda r: str(r["id"])):
        it = B.paws(r)
        if f"v2/{it['id']}" not in used_ids:
            pools[it["gold"]].append((r, it))
    rng = random.Random("v2|paws_fill")
    for v in pools.values():
        rng.shuffle(v)
    out = []
    for i in range(k):
        r, it = pools["true" if i % 2 == 0 else "false"][i // 2]
        out.append(make_item(f"v2/{it['id']}", "paws", it["group"], "noul", it["state"], it["question"],
                             [(o["key"], o["description"]) for o in it["options"]],
                             smoothed(["true", "false"], it["gold"]), it["gold"], template="paws",
                             cgroup="paws|" + hashlib.blake2b(r["sentence1"].encode(), digest_size=6).hexdigest(),
                             fill=True))
    return out


def condaqa_block(rows: list[dict]) -> list[dict]:
    """CondaQA *train*, all usable rows; cgroup = (passage, question): the same question over the original,
    paraphrase, scope and affirmative edits (consistency where answers agree, margin where they differ)."""
    out = []
    for r in rows:
        it = B.condaqa(r)
        if it is None:
            continue
        keys = [o["key"] for o in it["options"]]
        out.append(make_item(f"v2/{it['id']}", "condaqa", it["group"], "choice", it["state"], it["question"],
                             [(o["key"], o["description"]) for o in it["options"]], smoothed(keys, it["gold"]),
                             it["gold"], template="condaqa", edit=it["meta"]["edit"],
                             cgroup=f"condaqa|{it['group']}|{it['meta']['question_id']}"))
    return out


def cap_groups(items: list[dict], n: int, seed: str = "v2|cap") -> list[dict]:
    """At most n items, whole cgroups only (an edit group is never split), groups in a seeded order; keeps the input
    order of the kept items. n >= len(items) returns the items unchanged."""
    if n >= len(items):
        return items
    groups = defaultdict(list)
    for it in items:
        groups[it["meta"].get("cgroup") or it["id"]].append(it)
    order = sorted(groups)
    random.Random(seed).shuffle(order)
    keep, total = set(), 0
    for g in order:
        if total + len(groups[g]) <= n:
            keep.add(g)
            total += len(groups[g])
    return [it for it in items if (it["meta"].get("cgroup") or it["id"]) in keep]


NLI_DESCS = {"entailment": "the hypothesis must be true given the premise",
             "neutral": "the hypothesis may or may not be true given the premise",
             "contradiction": "the hypothesis cannot be true given the premise"}
ADEQUACY_Q = "The assistant response adequately and helpfully answers the user request."


def wanli_block(rows: list[dict], n: int, seed: str = "v2|wanli") -> list[dict]:
    """WANLI *train* as three-way NLI choice items (judgement pool, rev. 2 roadmap 0.8); gold labels."""
    rows = sorted(rows, key=lambda r: str(r["id"]))
    random.Random(seed).shuffle(rows)
    keys = list(NLI_DESCS)
    out = []
    for r in rows[:n]:
        out.append(make_item(f"v2/wanli/{r['id']}", "wanli", f"wanli/{r.get('pairID', r['id'])}", "choice",
                             f"Premise: {r['premise']}\nHypothesis: {r['hypothesis']}",
                             "How does the hypothesis relate to the premise?", [(k, NLI_DESCS[k]) for k in keys],
                             smoothed(keys, r["gold"]), r["gold"], template="wanli"))
    return out


def helpsteer2_block(rows: list[dict], n: int, exclude_prompts: set[str] = frozenset(),
                     seed: str = "v2|helpsteer2") -> list[dict]:
    """HelpSteer2 *train* adequacy yes/no items: helpfulness >= 3 -> true, <= 1 -> false (2 dropped), balanced
    50/50; prompts that also occur in held-out splits (the proxy dev set's source) are excluded."""
    pos, neg = [], []
    for i, r in enumerate(rows):
        if r["prompt"] in exclude_prompts or r["helpfulness"] == 2:
            continue
        (pos if r["helpfulness"] >= 3 else neg).append((i, r))
    rng = random.Random(seed)
    rng.shuffle(pos)
    rng.shuffle(neg)
    out = []
    for i, r in [*pos[: n // 2], *neg[: n - n // 2]]:
        gold = "true" if r["helpfulness"] >= 3 else "false"
        out.append(make_item(f"v2/helpsteer2/train/{i}", "helpsteer2",
                             f"helpsteer2/{hashlib.md5(r['prompt'].encode()).hexdigest()[:12]}", "noul",
                             f"User request:\n{r['prompt']}\n\nAssistant response:\n{r['response']}", ADEQUACY_Q,
                             [("true", None), ("false", None)], smoothed(["true", "false"], gold), gold,
                             template="helpsteer2_adequacy"))
    return sorted(out, key=lambda x: x["id"])


MUSIQUE_MAX_NGRAM = 8


def _norm(text: str) -> str:
    return " ".join(re.findall(r"\w+", text.lower()))


def _ngrams(text: str, n_max: int = MUSIQUE_MAX_NGRAM) -> set[str]:
    toks = re.findall(r"\w+", text.lower())
    return {" ".join(toks[i:i + n]) for n in range(1, n_max + 1) for i in range(len(toks) - n + 1)}


def musique_answer_pool(rows: list[dict]) -> dict[str, str]:
    """Normalised answer -> answer text over one split's answerable rows (the cross-question distractor pool)."""
    pool: dict[str, str] = {}
    for r in sorted(rows, key=lambda r: r["id"]):
        if r.get("answerable", True):
            pool.setdefault(_norm(r["answer"]), r["answer"].strip())
    pool.pop("", None)
    return pool


def musique_options(r: dict, pool: dict[str, str], rng: random.Random, k: int = 4) -> list[str] | None:
    """Gold answer + k-1 distractors with no surface cue to the label (Fable Q4). Every option is a span of this
    row's text: distractors are the question's intermediate (bridge) answers first, then other questions' answers
    that occur in its paragraphs, closest in word count to the gold answer. Title parity: when the gold answer is a
    paragraph title every distractor is one too (falling back to other paragraphs' titles that occur in the text),
    otherwise no option is a title. Rows whose gold answer is not in the paragraphs are skipped. Returns the shuffled
    option texts, or None when the row cannot be built."""
    gold = r["answer"].strip()
    paragraphs = " ".join(p["paragraph_text"] for p in r["paragraphs"])
    grams = _ngrams(paragraphs)
    titles = {_norm(p["title"]): p["title"].strip() for p in r["paragraphs"]}
    if _norm(gold) not in grams:
        return None
    gold_title = _norm(gold) in titles
    banned = {_norm(gold), *(_norm(a) for a in r.get("answer_aliases") or [])}
    picked: list[str] = []

    def take(x: str) -> None:
        n = _norm(x)
        if (len(picked) < k - 1 and n and n not in banned and (n in titles) == gold_title
                and n not in {_norm(y) for y in picked}):
            picked.append(x.strip())

    for d in (r.get("question_decomposition") or [])[:-1]:
        if _norm(d["answer"]) in grams:
            take(d["answer"])
    width = len(_norm(gold).split())  # closest word count first, ties in seeded order: length carries no label cue
    cross = sorted(n for n in grams if n in pool)
    for n in sorted(rng.sample(cross, len(cross)), key=lambda n: abs(len(n.split()) - width)):
        take(pool[n])
    if gold_title:
        for n in rng.sample(sorted(titles), len(titles)):
            if n in grams:
                take(titles[n])
    if len(picked) < k - 1:
        return None
    spans = [gold, *picked]
    rng.shuffle(spans)
    return spans


def musique_block(rows: list[dict], n: int, seed: str = "v2|musique") -> list[dict]:
    """MuSiQue-Ans *train* long-state items (rev. 2 roadmap 0.7): all 20 paragraphs as the state (about 2k tokens,
    so select-then-read fires in training), the answer vs three in-text distractors (musique_options)."""
    rng = random.Random(seed)
    pool = musique_answer_pool(rows)
    rows = sorted((r for r in rows if r.get("answerable", True)), key=lambda r: r["id"])
    rng.shuffle(rows)
    out = []
    for r in rows:
        spans = musique_options(r, pool, rng)
        if spans is None:
            continue
        gold = r["answer"].strip()
        keys = [f"a{j}" for j in range(4)]
        gk = keys[spans.index(gold)]
        state = "\n\n".join(f"{p['title']}: {p['paragraph_text']}" for p in r["paragraphs"])
        out.append(make_item(f"v2/musique/{r['id']}", "musique", f"musique/{r['id']}", "choice", state,
                             r["question"], list(zip(keys, spans, strict=True)), smoothed(keys, gk), gk,
                             template="musique"))
        if len(out) >= n:
            break
    return out


def _label_texts(items: list[dict]) -> dict[str, dict[str, str]]:
    out: dict[str, dict[str, str]] = {}
    for it in items:
        for o in it["options"]:
            out.setdefault(it["source"], {}).setdefault(o["key"], o["text"])
    return out


def applies_block(train: list[dict], n: int) -> list[dict]:
    """'The <aspect> of this text includes <label>.' yes/no from V1 train choice items: one true (gold) and one
    false (another label of the source) per base item, so the template's yes-rate is exactly 0.5."""
    labels = _label_texts(train)
    pool = sorted((it for it in train if it["source"] in APPLIES_ASPECT and it["type"] == "choice"),
                  key=lambda x: x["id"])
    random.Random("v2|applies").shuffle(pool)
    out = []
    for it in pool[: n // 2]:
        aspect = APPLIES_ASPECT[it["source"]]
        rng = random.Random(f"v2|applies|{it['id']}")
        other = rng.choice(sorted(k for k in labels[it["source"]] if k != it["gold"]))
        for gold, key in (("true", it["gold"]), ("false", other)):
            q = f"The {aspect} of this text includes {humanize_label(key)}."
            out.append(make_item(f"v2/applies/{it['id']}/{gold}", it["source"], it["group"], "noul", it["state"],
                                 q, [("true", None), ("false", None)], smoothed(["true", "false"], gold), gold,
                                 template=f"applies|{aspect}", label=key))
    return out


WIDE_SOURCES = ("banking77", "clinc150")


def _words(s: str) -> set[str]:
    return {w for w in s.lower().replace("_", " ").split() if len(w) > 2}


def wide_block(train: list[dict], n: int, ks: tuple[int, ...] = (24, 32, 48, 64)) -> list[dict]:
    """Wide option lists (L4) from V1 train intent items: gold + K-1 other labels of the source, alternately the K-1
    most word-similar labels (near) and a random draw. K stays within the schema's 64-option cap."""
    labels = _label_texts(train)
    pool = sorted((it for it in train if it["source"] in WIDE_SOURCES and it["type"] == "choice"
                   and isinstance(it["state"], str)), key=lambda x: x["id"])
    random.Random("v2|wide").shuffle(pool)
    out = []
    for i, it in enumerate(pool[:n]):
        lab = labels[it["source"]]
        k = min(ks[i % len(ks)], len(lab))
        others = sorted(x for x in lab if x != it["gold"])
        rng = random.Random(f"v2|wide|{it['id']}")
        if i % 2:
            pool_name = "random"
            pick = rng.sample(others, k - 1)
        else:
            pool_name = "near"
            gw = _words(it["gold"])
            pick = sorted(others, key=lambda x: (-len(gw & _words(x)) / max(1, len(gw | _words(x))), x))[: k - 1]
        keys = [it["gold"], *pick]
        rng.shuffle(keys)
        opts = [(x, _desc(lab[x], x)) for x in keys]
        out.append(make_item(f"v2/wide/{it['id']}/{pool_name}{k}", it["source"], it["group"], "choice", it["state"],
                             it["question"], opts, smoothed(keys, it["gold"]), it["gold"], pool=pool_name))
    return out


def ood_block(train: list[dict], n: int) -> list[dict]:
    """Outlier exposure from train: routing / intent option sets with an unrelated state. Without a none option the
    target is uniform (the answer is unknowable); with the reserved none-of-these option the target is that
    option. Half of the bases also yield the NOTA variant."""
    bases = sorted((it for it in train if it["source"] in OOD_SOURCES and it["type"] == "choice"
                    and 3 <= len(it["options"]) <= 63 and isinstance(it["state"], str)), key=lambda x: x["id"])
    unrelated = sorted(it["state"] for it in train if it["source"] in UNRELATED_SOURCES
                       and isinstance(it["state"], str))
    rng = random.Random("v2|ood")
    rng.shuffle(bases)
    out = []
    for it in bases[: n // 2]:
        r = random.Random(f"v2|ood|{it['id']}")
        other = unrelated[r.randrange(len(unrelated))]
        opts = [(o["key"], _desc(o["text"], o["key"])) for o in it["options"]]
        keys = [k for k, _ in opts]
        uni = {k: 1 / len(keys) for k in keys}
        out.append(make_item(f"v2/ood/{it['id']}/unrelated", it["source"], it["group"], "choice", other,
                             it["question"], opts, uni, keys[0], template=f"ood|{it['source']}", ood=True))
        out.append(make_item(f"v2/ood/{it['id']}/none", it["source"], it["group"], "choice", other, it["question"],
                             [*opts, (NONE_KEY, NONE_DESC)], smoothed([*keys, NONE_KEY], NONE_KEY), NONE_KEY,
                             template=f"ood_none|{it['source']}", ood=True))
    return out


def nota_distractor(it: dict, rate: float = 0.15) -> dict:
    """With probability `rate` (seeded by id) add the none-of-these option to a real choice item as a distractor
    with a tiny target, so the option is not a pure OOD signal."""
    if it["type"] != "choice" or len(it["options"]) >= 64 or random.Random(f"v2|nota|{it['id']}").random() >= rate:
        return it
    tgt = {**{k: v * (1 - 1e-3) for k, v in it["target"].items()}, NONE_KEY: 1e-3}
    opts = [*it["options"], {"key": NONE_KEY, "text": option_text("choice", NONE_KEY, NONE_DESC)}]
    return {**it, "options": opts, "target": tgt,
            "meta": {**it["meta"], "n_options": len(opts), "bucket": bucket_of(len(opts)), "nota_distractor": True}}


def noise_block(base: list[dict], n: int) -> list[dict]:
    """Noisy views of base items (same target); cgroup ties each view to its clean original (consistency)."""
    pool = sorted((it for it in base if isinstance(it["state"], str) and len(it["state"].split()) >= 5),
                  key=lambda x: x["id"])
    random.Random("v2|noise").shuffle(pool)
    out = []
    for i, it in enumerate(pool[:n]):
        v = NOISE_VARIANTS[i % len(NOISE_VARIANTS)]
        out.append({**it, "id": f"v2/noise/{it['id']}/{v}", "state": variant(it["state"], v, f"v2train|{it['id']}"),
                    "meta": {**it["meta"], "noise": v, "cgroup": f"noise|{it['id']}"}})
    return out


def mark_noise_originals(base: list[dict], noisy: list[dict]) -> list[dict]:
    ids = {x["meta"]["cgroup"].split("|", 1)[1] for x in noisy}
    return [{**it, "meta": {**it["meta"], "cgroup": f"noise|{it['id']}"}} if it["id"] in ids else it for it in base]


def injection_block(train: list[dict], per_item: int = 2) -> list[dict]:
    """V1 train injection / jailbreak items asked with `per_item` training wordings (V1's own plus seeded others);
    cgroup = the base item."""
    out = []
    for it in sorted((x for x in train if x["source"] in ("prompt_injections", "jailbreak")), key=lambda x: x["id"]):
        others = list(range(1, len(TRAIN_INJECTION_WORDINGS)))
        random.Random(f"v2|inj|{it['id']}").shuffle(others)
        for w in [0, *others[: per_item - 1]]:
            q = TRAIN_INJECTION_WORDINGS[w]
            out.append({**it, "id": f"v2/inj/{it['id']}/w{w}", "question": q,
                        "options": [{"key": o["key"], "text": option_text("noul", o["key"], None)}
                                    for o in it["options"]],
                        "meta": {**it["meta"], "template": f"injection|w{w}", "cgroup": f"inj|{it['id']}"}})
    return out


def _desc(text: str, key: str) -> str | None:
    base = humanize_label(key)
    return text[len(base) + 2:] if text.startswith(base + ": ") else (None if text == base else text)


def yes_rate_by_template(items: list[dict]) -> dict[str, float]:
    c = defaultdict(lambda: [0, 0])
    for it in items:
        if it["type"] == "noul":
            c[it["meta"]["template"]][0] += it["gold"] == "true"
            c[it["meta"]["template"]][1] += 1
    return {t: y / n for t, (y, n) in c.items()}


def balance_yes(items: list[dict], lo: float = 0.45, hi: float = 0.55) -> list[dict]:
    """Drop surplus items of the majority answer in every yes/no template whose yes-rate is outside [lo, hi]."""
    by = defaultdict(list)
    for it in items:
        by[it["meta"]["template"] if it["type"] == "noul" else None].append(it)
    out = list(by.pop(None, []))
    for _, v in sorted(by.items()):
        yes = [x for x in v if x["gold"] == "true"]
        no = [x for x in v if x["gold"] != "true"]
        rate = len(yes) / len(v)
        if lo <= rate <= hi:
            out += v
            continue
        major, minor = (yes, no) if rate > hi else (no, yes)
        keep = math.floor(len(minor) * (hi if rate > hi else 1 - lo) / (1 - (hi if rate > hi else 1 - lo)))
        major = sorted(major, key=lambda x: hashlib.blake2b(x["id"].encode(), digest_size=6).hexdigest())[:keep]
        out += minor + major
    return out


# --- 32M mix blocks (roadmap 32M §1.1; scripts/build_mix32.py) ---
NLI_YN_Q = "The premise implies the hypothesis: given the premise, the hypothesis must be true."
NLI_YN_DESCS = {"true": "Yes, the premise implies the hypothesis.",
                "false": "No, the hypothesis is neutral to or contradicted by the premise."}
ORDINAL_Q = "How helpful is the assistant response to the user request?"
HELPFULNESS_LEVELS = ("not helpful at all", "slightly helpful", "moderately helpful", "very helpful",
                      "extremely helpful")


def nli_yesno_block(rows: list[dict], source: str, n: int, seed: str) -> list[dict]:
    """NLI *train* rows {id, premise, hypothesis, gold in entailment / neutral / contradiction} binarised as yes/no:
    entailment -> true, the rest -> false, balanced 50 / 50 (the 32M yes/no judgement block)."""
    rows = sorted(rows, key=lambda r: str(r["id"]))
    rng = random.Random(f"{seed}|{source}")
    rng.shuffle(rows)
    pos = [r for r in rows if r["gold"] == "entailment"][: n // 2]
    neg = [r for r in rows if r["gold"] != "entailment"][: n - n // 2]
    out = []
    for r in pos + neg:
        gold = "true" if r["gold"] == "entailment" else "false"
        out.append(make_item(f"v2/{source}_yn/{r['id']}", source, f"{source}/{r.get('group', r['id'])}", "noul",
                             f"Premise: {r['premise']}\nHypothesis: {r['hypothesis']}", NLI_YN_Q,
                             [(k, NLI_YN_DESCS[k]) for k in ("true", "false")], smoothed(["true", "false"], gold), gold,
                             template=f"{source}_yesno"))
    return sorted(out, key=lambda x: x["id"])


def helpsteer2_ordinal_block(rows: list[dict], n: int, exclude_prompts: set[str] = frozenset(),
                             seed: str = "v2|helpsteer2_ord") -> list[dict]:
    """HelpSteer2 *train* helpfulness (0-4) as score items, balanced over the five levels as far as each allows;
    prompts in exclude_prompts (held-out splits, rows another block uses) are skipped."""
    by: dict[int, list[tuple[int, dict]]] = defaultdict(list)
    for i, r in enumerate(rows):
        if r["prompt"] not in exclude_prompts:
            by[int(r["helpfulness"])].append((i, r))
    rng = random.Random(seed)
    for v in by.values():
        rng.shuffle(v)
    picked, levels = [], sorted(by)
    while len(picked) < n and any(by[lv] for lv in levels):
        for lv in levels:
            if by[lv] and len(picked) < n:
                picked.append(by[lv].pop())
    keys = [str(j) for j in range(5)]
    out = []
    for i, r in picked:
        gold = str(int(r["helpfulness"]))
        out.append(make_item(f"v2/helpsteer2_ord/train/{i}", "helpsteer2",
                             f"helpsteer2/{hashlib.md5(r['prompt'].encode()).hexdigest()[:12]}", "score",
                             f"User request:\n{r['prompt']}\n\nAssistant response:\n{r['response']}", ORDINAL_Q,
                             list(zip(keys, HELPFULNESS_LEVELS, strict=True)), smoothed(keys, gold), gold,
                             template="helpsteer2_ordinal"))
    return sorted(out, key=lambda x: x["id"])


def rows_block(rows: list, n: int, seed: str, block: str, used: set[str] = frozenset(),
               gold_conf: float = 0.9) -> list[dict]:
    """n items from source Rows (mayaz.data.sources) not in `used` (row ids), one option-count view per row
    (items.derive_items), smoothed-gold targets; salted order."""
    from mayaz.data.items import derive_items

    rows = sorted((r for r in rows if r.row_id not in used), key=lambda r: r.row_id)
    random.Random(f"{seed}|{block}").shuffle(rows)
    out = []
    for r in rows[:n]:
        keys = [o["key"] for o in r.options]
        for it in derive_items(r, smoothed(keys, r.gold, gold_conf), "gold_v2", False, 1, 0):
            it["meta"].update({"block": block, "template": template_of(it["source"], it["type"], it["question"])})
            out.append(it)
    return out

