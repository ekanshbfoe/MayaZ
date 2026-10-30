"""32M Phase 1.1 (D1): proxy-dev-32, the second selection set (doc/V2_32M_ROADMAP.md §1.1, §6.1). Kaggle CPU only.

Usage: python scripts/build_proxy_dev_32.py --jevbench DIR [--train data/mayaz_v2_17m/train_r9_nodrop.jsonl]
           [--out data/mayaz_v2_32m] [--seed 0]
Engineer decision 2026-10-30: the 32M mix trains the routing / intent / ordinal blocks, so the 17M proxy's families
stop measuring transfer (Fable B10). proxy-dev-32 keeps the same eight families (mayaz.proxy scores them unchanged)
but draws every item from a source reserved for evaluation, which the 32M mix may not use:
  intent           HWU64 test, SNIPS test (DeepPavlov mirrors)                     choice, K in {4,6,8} / {4,6,7}
  routing          API-Bank level-1 test: next API for the dialogue                 choice, K in {3,4,6}
  extraction       SQuAD v1.1 validation (17M proxy builder; 17M proxy states dropped) choice, K=4
  fact             StrategyQA (facts as the passage)                                noul
  adequacy         UltraFeedback helpfulness >= 4 vs <= 2                           noul
  ordinal          Yelp review stars test                                           score (5)
  nli              RTE validation, SciTail test: entailment vs not                  choice (2)
  multi_hop_long   2WikiMultihopQA validation, bridge questions, all 10 paragraphs  choice, K=4 (v2mix.musique_options)
Dropped before the allocation, and counted: exact state overlap with every local item file (V1, V2, the 17M train
files, holdout-32 = the V1 test split, calib, Gate 1, the 17M proxy, yes/no dev, JevBench public), then MinHash near
duplicates (>= 0.6) of the calib files, holdout-32, JevBench public and the current train file. HWU64 is the text
ancestor of SLURP / MASSIVE, which V1 trains on, so the train-file near-duplicate scan matters for intent; the drop
counts are in the manifest. The 32M mix must scan against this set (scan_train_overlap.py --extra) before training.
Writes OUT/proxy_dev_32_{A,B}.jsonl (halves by group hash) and OUT/proxy_dev_32_manifest.json (aggregates only).
Gate: recipe-level split-half reliability >= 0.8 (scripts/proxy_gate.py), measured after scoring.
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import importlib.util
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

from mayaz.data.dedupe import exact_key, minhash_signature
from mayaz.data.schema import validate_item
from mayaz.data.sources import AMAZON_LEVELS, SOURCES
from mayaz.data.v2mix import make_item, musique_answer_pool, musique_options, smoothed
from mayaz.eval.metrics import bucket_of
from mayaz.text import state_text

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("build_proxy_dev", ROOT / "scripts/build_proxy_dev.py")
base = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(base)

SALT = "mayaz-v2-proxy32-2026-10"
ALLOC = base.ALLOC
JEV_FAMILY = base.JEV_FAMILY
GOLD_CONF, NEAR_DUP = base.GOLD_CONF, base.NEAR_DUP
HF = {"hwu64": "DeepPavlov/hwu64", "snips": "DeepPavlov/snips", "api_bank": "liminghao1630/API-Bank",
      "squad": "rajpurkar/squad", "strategyqa": "ChilleD/StrategyQA", "ultrafeedback": "openbmb/UltraFeedback",
      "yelp": "Yelp/yelp_review_full", "rte": "nyu-mll/glue", "scitail": "allenai/scitail",
      "2wiki": "framolfese/2WikiMultihopQA"}
LICENCES = {"hwu64": "cc-by-4.0 (original release; mirror card has none)", "snips": "unverified (mirror card has none)",
            "api_bank": "mit", "squad": "cc-by-sa-4.0", "strategyqa": "mit", "ultrafeedback": "mit",
            "yelp": "Yelp dataset terms (non-commercial; evaluation only)", "rte": "GLUE RTE (research use)",
            "scitail": "apache-2.0", "2wiki": "apache-2.0"}
EXACT_GLOBS = ("data/mayaz_v1/*.jsonl", "data/mayaz_v1/eval/*.jsonl", "data/mayaz_v2/*.jsonl",
               "data/mayaz_v2_17m/*.jsonl", "data/mayaz_v2_32m/holdout_32*.jsonl", "data/gate1/suites/*.jsonl",
               "data/proxy_dev/*.jsonl", "data/yesno_dev/*.jsonl")
NEAR_GLOBS = ("data/mayaz_v1/calib*.jsonl", "data/mayaz_v1/test.jsonl", "data/mayaz_v2*/calib*.jsonl",
              "data/gate1/suites/*.jsonl")
NLI_DESCS = {"entailment": "the hypothesis must be true given the premise",
             "not_entailment": "the hypothesis is not established by the premise"}
API_RE = re.compile(r'\{"name": "([^"]+)", "description": "([^"]*)"')


def _meta(it: dict, fam: str) -> dict:
    it["meta"].update(family=fam, jev_family=JEV_FAMILY[fam], n_options=len(it["options"]),
                      bucket=bucket_of(len(it["options"])))
    return it


def _subset(it: dict, gold: str, k: int, rng: random.Random) -> dict:
    it["options"] = base._choice_subset(it["options"], gold, k, rng)
    it["target"] = smoothed([o["key"] for o in it["options"]], gold, GOLD_CONF)
    return it


def intent_items(rows: list[dict], names: list[str], src: str, ks: tuple[int, ...], rng: random.Random) -> list[dict]:
    """rows: {"utterance", "label"} with label indexing names (DeepPavlov layout)."""
    out = []
    for i, r in enumerate(rows):
        gold = names[r["label"]]
        it = make_item(f"proxy32/intent/{src}/test/{i}", src, f"intent/{src}/{i}", "choice", r["utterance"],
                       "Which intent does this user request express?", [(n, None) for n in names],
                       smoothed(names, gold, GOLD_CONF), gold)
        out.append(_meta(_subset(it, gold, rng.choice(ks), rng), "intent"))
    return out


def api_pool(rows: list[dict]) -> dict[str, str]:
    """API name -> description over every API the rows' instructions list."""
    pool: dict[str, str] = {}
    for r in rows:
        for name, desc in API_RE.findall(r["instruction"]):
            pool.setdefault(name, desc)
    return pool


def routing_items(rows: list[dict], rng: random.Random) -> list[dict]:
    """API-Bank level-1 rows: the dialogue so far is the state; options are the APIs the row lists, topped up with
    other APIs from the pool to K; gold is the API of the expected request."""
    pool = api_pool(rows)
    names = sorted(pool)
    out = []
    for r in rows:
        m = re.match(r"API-Request: \[(\w+)\(", r["expected_output"])
        listed = [n for n, _ in API_RE.findall(r["instruction"])]
        if not m or m[1] not in listed:
            continue
        gold, k = m[1], rng.choice((3, 4, 6))
        extra = [n for n in names if n not in listed]
        opts = listed[:k] if gold in listed[:k] else [gold, *[n for n in listed if n != gold][:k - 1]]
        opts += rng.sample(extra, k - len(opts))
        rng.shuffle(opts)
        state = r["input"].replace("Generate API Request:", "").strip()
        # API-Bank row ids restart in every file: the file stem makes the item id unique (fixed 2026-10-30)
        it = make_item(f"proxy32/routing/api_bank/{Path(r['file']).stem}/{r['id']}", "api_bank",
                       f"routing/{r['file']}", "choice", state, "Which API should the assistant call next?",
                       [(n, pool[n]) for n in opts], smoothed(opts, gold, GOLD_CONF), gold)
        out.append(_meta(it, "routing"))
    return out


def fact_items(rows: list[dict]) -> list[dict]:
    """StrategyQA rows {"qid", "question", "answer", "facts"}: the facts are the passage."""
    out = []
    for r in rows:
        if not (r.get("facts") or "").strip():
            continue
        gold = "true" if r["answer"] else "false"
        it = make_item(f"proxy32/fact/strategyqa/{r['qid']}", "strategyqa", f"fact/{r['qid']}", "noul", r["facts"],
                       r["question"].strip(), [("false", "No, according to the passage."),
                                               ("true", "Yes, according to the passage.")],
                       smoothed(["false", "true"], gold, GOLD_CONF), gold)
        out.append(_meta(it, "fact"))
    return out


def adequacy_items(rows: list[dict], rng: random.Random) -> list[dict]:
    """UltraFeedback rows: one rated completion per instruction, helpfulness >= 4 true, <= 2 false, 3 skipped."""
    out = []
    for i, r in enumerate(rows):
        rated = []
        for c in r["completions"]:
            try:
                h = int(c["annotations"]["helpfulness"]["Rating"])
            except (KeyError, TypeError, ValueError):
                continue
            if h != 3 and (c.get("response") or "").strip():
                rated.append((h, c["response"]))
        if not rated:
            continue
        h, resp = rng.choice(rated)
        gold = "true" if h >= 4 else "false"
        grp = hashlib.md5(r["instruction"].encode()).hexdigest()[:12]
        it = make_item(f"proxy32/adequacy/ultrafeedback/train/{i}", "ultrafeedback", f"adequacy/{grp}", "noul",
                       f"User request:\n{r['instruction']}\n\nAssistant response:\n{resp}",
                       "The assistant response adequately and helpfully answers the user request.",
                       [("true", None), ("false", None)], smoothed(["true", "false"], gold, GOLD_CONF), gold)
        out.append(_meta(it, "adequacy"))
    return out


def ordinal_items(rows: list[dict]) -> list[dict]:
    """Yelp rows {"label" 0-4, "text"} on the Amazon five-level scale (the same question as amazon_reviews)."""
    keys = [str(j) for j in range(5)]
    out = []
    for i, r in enumerate(rows):
        gold = str(int(r["label"]))
        it = make_item(f"proxy32/ordinal/yelp/test/{i}", "yelp", f"ordinal/yelp/{i}", "score",
                       r["text"].replace("\\n", "\n"), SOURCES["amazon_reviews"].question,
                       list(zip(keys, AMAZON_LEVELS, strict=True)), smoothed(keys, gold, GOLD_CONF), gold)
        out.append(_meta(it, "ordinal"))
    return out


def nli_items(rte: list[dict], scitail: list[dict]) -> list[dict]:
    """RTE validation (label 0 entailment, 1 not) and SciTail snli_format test (entailment / neutral)."""
    keys = list(NLI_DESCS)
    pairs = [("rte", f"validation/{r['idx']}", r["sentence1"], r["sentence2"], keys[r["label"]])
             for r in rte if r["label"] in (0, 1)]
    pairs += [("scitail", f"test/{i}", r["sentence1"], r["sentence2"],
               "entailment" if r["gold_label"] == "entailment" else "not_entailment")
              for i, r in enumerate(scitail) if r["gold_label"] in ("entailment", "neutral")]
    out = []
    for src, rid, p, h, gold in pairs:
        grp = hashlib.md5(p.encode()).hexdigest()[:12]
        it = make_item(f"proxy32/nli/{src}/{rid}", src, f"nli/{grp}", "choice", f"Premise: {p}\nHypothesis: {h}",
                       "Does the premise establish the hypothesis?", [(k, NLI_DESCS[k]) for k in keys],
                       smoothed(keys, gold, GOLD_CONF), gold)
        out.append(_meta(it, "nli"))
    return out


def twowiki_row(r: dict) -> dict:
    """2WikiMultihopQA row -> the MuSiQue layout musique_options reads (evidence objects are the bridge answers)."""
    ctx = r["context"]
    return {"id": r["id"], "question": r["question"], "answer": r["answer"], "answerable": True,
            "paragraphs": [{"title": t, "paragraph_text": " ".join(s)}
                           for t, s in zip(ctx["title"], ctx["sentences"], strict=True)],
            "question_decomposition": [{"answer": e[2]} for e in r.get("evidences") or []]}


def multi_hop_items(rows: list[dict], rng: random.Random) -> list[dict]:
    """Comparison questions name both candidates, so any out-of-question distractor is a surface cue: only the
    compositional / inference (bridge) questions are kept, and yes/no answers are skipped."""
    rows = [twowiki_row(r) for r in rows if r["answer"].strip().lower() not in ("yes", "no")
            and r.get("type") not in ("comparison", "bridge_comparison")]
    pool = musique_answer_pool(rows)
    out = []
    for r in rows:
        spans = musique_options(r, pool, rng)
        if spans is None:
            continue
        gold = r["answer"].strip()
        keys = [f"a{j}" for j in range(4)]
        gk = keys[spans.index(gold)]
        state = "\n\n".join(f"{p['title']}: {p['paragraph_text']}" for p in r["paragraphs"])
        it = make_item(f"proxy32/multi_hop_long/2wiki/validation/{r['id']}", "2wiki", f"multi_hop/{r['id']}",
                       "choice", state, r["question"], list(zip(keys, spans, strict=True)),
                       smoothed(keys, gk, GOLD_CONF), gk)
        out.append(_meta(it, "multi_hop_long"))
    return out


def select(pools: dict[str, list[dict]], alloc: dict[str, int], keys: set[str], near_sigs: np.ndarray,
           seed: int) -> tuple[list[dict], dict]:
    """Per family: salted shuffle, drop exact overlap / duplicate states / invalid items / near duplicates, keep the
    first alloc[fam]. Returns the kept items and the per-family drop report."""
    items, report = [], {}
    for fam, pool in pools.items():
        rng = random.Random(f"{SALT}|{seed}|{fam}")
        pool = list(pool)
        rng.shuffle(pool)
        seen, kept, drops = set(), [], Counter()
        for it in pool:
            st = state_text(it["state"])
            k = exact_key(st, "")
            if k in keys:
                drops["exact_overlap"] += 1
                continue
            if k in seen:
                drops["duplicate_state"] += 1
                continue
            if validate_item(it):
                drops["invalid"] += 1
                continue
            if len(near_sigs) and float((near_sigs == minhash_signature(st)).mean(1).max()) >= NEAR_DUP:
                drops["near_duplicate"] += 1
                continue
            seen.add(k)
            kept.append(it)
            if len(kept) >= alloc[fam]:
                break
        report[fam] = {"jev_family": JEV_FAMILY[fam], "pool": len(pool), "kept": len(kept), "dropped": dict(drops),
                       "by_source": dict(Counter(x["source"] for x in kept)),
                       "gold": dict(Counter(x["gold"] for x in kept)) if fam in ("fact", "adequacy", "nli") else None}
        items += kept
    return items, report


def split_halves(items: list[dict]) -> dict[str, list[dict]]:
    ids = [it["id"] for it in items]
    if len(set(ids)) != len(ids):  # scorers key correctness by id: a repeated id silently overwrites an item
        raise ValueError(f"{len(ids) - len(set(ids))} repeated item ids")
    halves: dict[str, list[dict]] = defaultdict(list)
    for it in items:
        h = "AB"[int(hashlib.sha256(f"{SALT}|{it['group']}".encode()).hexdigest(), 16) % 2]
        it["meta"]["half"] = h
        halves[h].append(it)
    return halves


def _files(globs: tuple[str, ...]) -> list[Path]:
    return sorted({Path(f) for g in globs for f in glob.glob(str(ROOT / g))})


def _states(f: Path) -> list[str]:
    out = []
    for x in open(f):
        if x.strip():
            s = json.loads(x)["state"]
            out.append(s if isinstance(s, str) else state_text(s))
    return out


def _jevbench_states(jb: Path) -> list[str]:
    return [r["state"] if isinstance(r["state"], str) else json.dumps(r["state"])
            for f in sorted((jb / "datasets/public").glob("*.jsonl")) for r in base._jsonl(f)]


def _pq(hf_key: str, config: str, split: str, name: str) -> list[dict]:
    return pq.read_table(base._parquet_split(HF[hf_key], config, split, name)).to_pylist()


def fetch_pools(rng_for) -> dict[str, list[dict]]:
    hwu_names = [r["name"] for r in sorted(_pq("hwu64", "intents", "intents", "hwu64_intents"), key=lambda r: r["id"])]
    snips_names = [r["name"] for r in sorted(_pq("snips", "intents", "intents", "snips_intents"),
                                             key=lambda r: r["id"])]
    api = json.loads(Path(hf_hub_download(HF["api_bank"], "test-data/level-1-api.json",
                                          repo_type="dataset")).read_text())
    extraction = base.extraction(rng_for("extraction"))
    for it in extraction:  # the 17M builder's items, renamed; 17M proxy states are dropped as exact overlap
        it["id"] = it["id"].replace("proxy/", "proxy32/", 1)
        _meta(it, "extraction")
    return {"intent": intent_items(_pq("hwu64", "default", "test", "hwu64"), hwu_names, "hwu64", (4, 6, 8),
                                   rng_for("intent"))
            + intent_items(_pq("snips", "default", "test", "snips"), snips_names, "snips", (4, 6, 7),
                           rng_for("intent/snips")),
            "routing": routing_items(api, rng_for("routing")),
            "extraction": extraction,
            "fact": fact_items(_pq("strategyqa", "default", "test", "strategyqa")),
            "adequacy": adequacy_items(_pq("ultrafeedback", "default", "train", "ultrafeedback"),
                                       rng_for("adequacy")),
            "ordinal": ordinal_items(_pq("yelp", "yelp_review_full", "test", "yelp")),
            "nli": nli_items(_pq("rte", "rte", "validation", "rte"), _pq("scitail", "snli_format", "test", "scitail")),
            "multi_hop_long": multi_hop_items(_pq("2wiki", "default", "validation", "2wiki"),
                                              rng_for("multi_hop_long"))}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--jevbench", required=True, help="JevBench checkout (datasets/public)")
    ap.add_argument("--train", default=str(ROOT / "data/mayaz_v2_17m/train_r9_nodrop.jsonl"))
    ap.add_argument("--out", default=str(ROOT / "data/mayaz_v2_32m"))
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    exact_files, near_files = _files(EXACT_GLOBS), [*_files(NEAR_GLOBS), Path(a.train)]
    keys = {exact_key(state_text(s), "") for f in exact_files for s in _states(f)}
    near_texts = [s for f in near_files for s in _states(f)] + _jevbench_states(Path(a.jevbench))
    keys |= {exact_key(s, "") for s in _jevbench_states(Path(a.jevbench))}
    near_sigs = np.stack([minhash_signature(t) for t in near_texts])
    print(f"protected: {len(keys)} exact keys from {len(exact_files)} files + JevBench; {len(near_texts)} near texts")
    pools = fetch_pools(lambda fam: random.Random(f"{SALT}|{a.seed}|build|{fam}"))
    items, fams = select(pools, ALLOC, keys, near_sigs, a.seed)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    report = {"label": "MayaZ V2 proxy-dev-32 (aggregates only)", "salt": SALT, "seed": a.seed, "licences": LICENCES,
              "revisions": {k: base._rev(h) for k, h in HF.items()}, "families": fams,
              "protected": {"exact_files": [str(f.relative_to(ROOT)) for f in exact_files],
                            "near_files": [str(f.relative_to(ROOT)) if f.is_relative_to(ROOT) else str(f)
                                           for f in near_files] + ["jevbench public"],
                            "exact_keys": len(keys), "near_texts": len(near_texts)}}
    for h, xs in sorted(split_halves(items).items()):
        p = out / f"proxy_dev_32_{h}.jsonl"
        p.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in xs))
        report[f"half_{h}"] = {"n": len(xs), "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
                               "by_family": dict(Counter(x["meta"]["family"] for x in xs)),
                               "by_type": dict(Counter(x["type"] for x in xs))}
    report["n"] = len(items)
    report["gaps"] = ["temporal_numeric", "probability", "tradeoff", "ambiguous", "trap/adversarial"]
    (out / "proxy_dev_32_manifest.json").write_text(json.dumps(report, indent=1))
    print(json.dumps({k: v for k, v in report.items() if k in ("n", "families", "half_A", "half_B")}, indent=1))


if __name__ == "__main__":
    main()
