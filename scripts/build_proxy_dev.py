"""Phase 0.4: the JevBench-free proxy dev set (about 1,500 items, halves A and B) used to select recipes and soups.

Usage: python scripts/build_proxy_dev.py [--out data/proxy_dev] [--seed 0]
Engineer decisions 2026-10-15: JevBench is removed from selection; this set mirrors JevBench's families from
validation/test splits only (never train), licence-allowed sources, and nothing that overlaps training data,
calib, Gate 1, V1 eval/test or JevBench public items (exact state match, then MinHash near-duplicates).
Gate 0.4 (replacement): recipe-level split-half reliability >= 0.8, content validity, agreement reported.

Families (JevBench family it mirrors -> source split):
  intent           easy+standard intent   MASSIVE intent validation, CLINC150 (plus) validation    choice, K in {4,6,8}
  routing          routing/tool_selection MASSIVE scenario validation                               choice, K in {3,4,6}
  extraction       extraction            SQuAD v1.1 validation, gold span vs other answers in context choice, K=4
  fact             fact                  BoolQ validation rows not in V1 eval                       noul
  adequacy         adequacy/judge_hard   HelpSteer2 validation, helpfulness >= 3 vs <= 1            noul
  ordinal          ordinal               HelpSteer2 validation helpfulness 0-4, Amazon reviews val   score
  nli              policy                WANLI test                                                 choice (3)
  multi_hop_long   multi_hop/long_policy MuSiQue-Ans dev (official release), all 20 paragraphs      choice, K=4
                                         (distractors: v2mix.musique_options, in-text spans, title parity)
Gaps (no clean public source): temporal_numeric, probability, tradeoff, ambiguous, trap/adversarial.
Writes OUT/proxy_dev_A.jsonl, OUT/proxy_dev_B.jsonl, OUT/manifest.json (aggregates, revisions, sha256).
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import random
import urllib.parse
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import HfApi, hf_hub_download

from mayaz.data.dedupe import exact_key, minhash_signature
from mayaz.data.schema import validate_item
from mayaz.data.sources import convert
from mayaz.data.v2mix import make_item, musique_answer_pool, musique_options, smoothed
from mayaz.eval.metrics import bucket_of
from mayaz.text import state_text

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw"
SALT = "mayaz-v2-proxy-2026-10"
ALLOC = {"intent": 250, "routing": 150, "extraction": 200, "fact": 150, "adequacy": 200, "ordinal": 150, "nli": 250,
         "multi_hop_long": 150}
JEV_FAMILY = {"intent": "intent", "routing": "routing/tool_selection", "extraction": "extraction", "fact": "fact",
              "adequacy": "adequacy/judge_hard", "ordinal": "ordinal", "nli": "policy",
              "multi_hop_long": "multi_hop/long_policy"}
LICENCES = {"massive": "cc-by-4.0", "clinc150": "cc-by-3.0", "squad": "cc-by-sa-4.0", "boolq": "cc-by-sa-3.0",
            "helpsteer2": "cc-by-4.0", "amazon_reviews": "apache-2.0", "wanli": "cc-by-4.0", "musique": "cc-by-4.0"}
GOLD_CONF = 0.99  # schema needs strictly positive targets; evaluation reads only "gold"
NEAR_DUP = 0.6  # MinHash Jaccard estimate at or above which a proxy state counts as a near-duplicate
DS_API = "https://datasets-server.huggingface.co/parquet?dataset="


def _jsonl(p: Path) -> list[dict]:
    return [json.loads(x) for x in open(p) if x.strip()]


def _parquet_split(hf_id: str, config: str, split: str, name: str) -> Path:
    """data/raw/<name>/<split>.parquet via the datasets-server parquet export (as scripts/fetch_raw.py)."""
    dest = RAW / name / f"{split}.parquet"
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(DS_API + urllib.parse.quote(hf_id, safe="")) as r:
            files = [f["url"] for f in json.load(r)["parquet_files"] if f["config"] == config and f["split"] == split]
        if not files:
            raise SystemExit(f"{hf_id}: no parquet for {config}/{split}")
        with urllib.request.urlopen(files[0]) as r, open(dest, "wb") as f:
            f.write(r.read())
    return dest


def _rev(hf_id: str) -> str:
    return HfApi().dataset_info(hf_id).sha


def _choice_subset(row_opts: list[dict], gold: str, k: int, rng: random.Random) -> list[dict]:
    others = [o for o in row_opts if o["key"] != gold]
    pick = rng.sample(others, min(k - 1, len(others))) + [next(o for o in row_opts if o["key"] == gold)]
    rng.shuffle(pick)
    return pick


def _from_row(row, fam: str, k: int | None, rng: random.Random) -> dict:
    opts = row.options if k is None else _choice_subset(row.options, row.gold, k, rng)
    keys = [o["key"] for o in opts]
    return {"id": f"proxy/{fam}/{row.row_id}", "source": row.source, "group": f"{fam}/{row.group}",
            "type": row.type, "state": row.state, "question": row.question, "options": opts,
            "target": smoothed(keys, row.gold, GOLD_CONF), "gold": row.gold, "hard_negatives": [],
            "meta": {"family": fam, "jev_family": JEV_FAMILY[fam], "n_options": len(opts),
                     "bucket": bucket_of(len(opts))}}


def intent(rng: random.Random) -> list[dict]:
    out = []
    t = pq.read_table(_parquet_split("mteb/amazon_massive_intent", "en", "validation", "massive")).to_pylist()
    for row in convert("massive", t, "validation"):
        out.append(_from_row(row, "intent", rng.choice((4, 6, 8)), rng))
    t = pq.read_table(_parquet_split("clinc/clinc_oos", "plus", "validation", "clinc150")).to_pylist()
    for row in convert("clinc150", t, "validation"):
        if row.gold != "oos":
            out.append(_from_row(row, "intent", rng.choice((4, 6, 8)), rng))
    return out


def routing(rng: random.Random) -> list[dict]:
    t = pq.read_table(_parquet_split("mteb/amazon_massive_scenario", "en", "validation",
                                     "massive_scenario")).to_pylist()
    names = sorted({r["label"] for r in t})
    out = []
    for i, r in enumerate(t):
        opts = [(n, f"route to the {n.replace('_', ' ')} assistant") for n in names]
        it = make_item(f"proxy/routing/massive_scenario/validation/{i}", "massive", f"routing/{r['id']}", "choice",
                       r["text"], "Which assistant domain should handle this request?", opts,
                       smoothed(names, r["label"], GOLD_CONF), r["label"], family="routing",
                       jev_family=JEV_FAMILY["routing"])
        it["options"] = _choice_subset(it["options"], r["label"], rng.choice((3, 4, 6)), rng)
        it["target"] = smoothed([o["key"] for o in it["options"]], r["label"], GOLD_CONF)
        it["meta"]["n_options"] = len(it["options"])
        it["meta"]["bucket"] = bucket_of(len(it["options"]))
        out.append(it)
    return out


def extraction(rng: random.Random) -> list[dict]:
    p = hf_hub_download("rajpurkar/squad", "plain_text/validation-00000-of-00001.parquet", repo_type="dataset")
    by_ctx: dict[str, list[dict]] = defaultdict(list)
    for r in pq.read_table(p).to_pylist():
        by_ctx[r["context"]].append(r)
    out = []
    for ctx, rows in by_ctx.items():
        answers = {r["id"]: r["answers"]["text"][0].strip() for r in rows if r["answers"]["text"]}
        for r in rows:
            gold = answers.get(r["id"])
            pool = sorted({a for i, a in answers.items() if i != r["id"] and a.lower() != (gold or "").lower()})
            if not gold or len(pool) < 3:
                continue
            spans = [gold, *rng.sample(pool, 3)]
            rng.shuffle(spans)
            keys = [f"s{j}" for j in range(4)]
            gk = keys[spans.index(gold)]
            grp = f"extraction/{hashlib.md5(ctx.encode()).hexdigest()[:12]}"
            out.append(make_item(f"proxy/extraction/squad/{r['id']}", "squad", grp, "choice", ctx, r["question"],
                                 list(zip(keys, spans, strict=True)), smoothed(keys, gk, GOLD_CONF), gk,
                                 family="extraction", jev_family=JEV_FAMILY["extraction"]))
    return out


def fact(rng: random.Random) -> list[dict]:
    t = pq.read_table(RAW / "boolq/test.parquet").to_pylist()  # V1's boolq "test" is the validation split
    used = {r["row_id"] for r in _jsonl(ROOT / "data/mayaz_v1/eval/boolq.jsonl")}  # V1 eval files hold raw Rows
    out = []
    for row in convert("boolq", [{**r, "_idx": i} for i, r in enumerate(t)], "test"):
        if row.row_id not in used:
            out.append(_from_row(row, "fact", None, rng))
    return out


def _helpsteer2() -> list[dict]:
    p = hf_hub_download("nvidia/HelpSteer2", "validation.jsonl.gz", repo_type="dataset")
    return [json.loads(x) for x in gzip.open(p, "rt")]


def adequacy(rng: random.Random) -> list[dict]:
    out = []
    for i, r in enumerate(_helpsteer2()):
        h = r["helpfulness"]
        if h == 2:
            continue
        gold = "true" if h >= 3 else "false"
        state = f"User request:\n{r['prompt']}\n\nAssistant response:\n{r['response']}"
        out.append(make_item(f"proxy/adequacy/helpsteer2/validation/{i}", "helpsteer2",
                             f"adequacy/{hashlib.md5(r['prompt'].encode()).hexdigest()[:12]}", "noul", state,
                             "The assistant response adequately and helpfully answers the user request.",
                             [("true", None), ("false", None)], smoothed(["true", "false"], gold, GOLD_CONF), gold,
                             family="adequacy", jev_family=JEV_FAMILY["adequacy"]))
    return out


def ordinal(rng: random.Random) -> list[dict]:
    out = []
    levels = ["not helpful at all", "slightly helpful", "partly helpful", "mostly helpful", "fully helpful"]
    for i, r in enumerate(_helpsteer2()):
        keys = [str(j) for j in range(5)]
        gold = str(int(r["helpfulness"]))
        state = f"User request:\n{r['prompt']}\n\nAssistant response:\n{r['response']}"
        out.append(make_item(f"proxy/ordinal/helpsteer2/validation/{i}", "helpsteer2",
                             f"ordinal/{hashlib.md5(r['prompt'].encode()).hexdigest()[:12]}", "score", state,
                             "How helpful is the assistant response?", list(zip(keys, levels, strict=True)),
                             smoothed(keys, gold, GOLD_CONF), gold, family="ordinal", jev_family=JEV_FAMILY["ordinal"]))
    t = pq.read_table(_parquet_split("SetFit/amazon_reviews_multi_en", "default", "validation", "amazon_reviews"))
    for row in convert("amazon_reviews", [{**r, "_idx": i} for i, r in enumerate(t.to_pylist())], "validation"):
        out.append(_from_row(row, "ordinal", None, rng))
    return out


def nli(rng: random.Random) -> list[dict]:
    p = hf_hub_download("alisawuffles/WANLI", "test.jsonl", repo_type="dataset")
    descs = {"entailment": "the hypothesis must be true given the premise",
             "neutral": "the hypothesis may or may not be true given the premise",
             "contradiction": "the hypothesis cannot be true given the premise"}
    out = []
    for r in _jsonl(Path(p)):
        g = r["gold"]
        keys = list(descs)
        out.append(make_item(f"proxy/nli/wanli/test/{r['id']}", "wanli", f"nli/{r.get('pairID', r['id'])}", "choice",
                             f"Premise: {r['premise']}\nHypothesis: {r['hypothesis']}",
                             "How does the hypothesis relate to the premise?", [(k, descs[k]) for k in keys],
                             smoothed(keys, g, GOLD_CONF), g, family="nli", jev_family=JEV_FAMILY["nli"]))
    return out


def multi_hop_long(rng: random.Random) -> list[dict]:
    rows = _jsonl(RAW / "musique/data/musique_ans_v1.0_dev.jsonl")
    # answer-like spans: dev's pool alone is too small to length-match distractors; train answers only filter this
    # row's own n-grams, so no train text enters the proxy
    pool = {**musique_answer_pool(_jsonl(RAW / "musique/data/musique_ans_v1.0_train.jsonl")),
            **musique_answer_pool(rows)}
    out = []
    for r in rows:
        if not r.get("answerable", True):
            continue
        spans = musique_options(r, pool, rng)  # shared with the training block (Fable Q4: no title distractors)
        if spans is None:
            continue
        gold = r["answer"].strip()
        keys = [f"a{j}" for j in range(4)]
        gk = keys[spans.index(gold)]
        state = "\n\n".join(f"{p['title']}: {p['paragraph_text']}" for p in r["paragraphs"])
        out.append(make_item(f"proxy/multi_hop_long/musique/dev/{r['id']}", "musique", f"multi_hop/{r['id']}",
                             "choice", state, r["question"], list(zip(keys, spans, strict=True)),
                             smoothed(keys, gk, GOLD_CONF), gk, family="multi_hop_long",
                             jev_family=JEV_FAMILY["multi_hop_long"]))
    return out


def protected_keys() -> tuple[set[str], list[str]]:
    """Exact state keys of everything the proxy may not overlap, and the texts used for the near-duplicate scan."""
    keys, near = set(), []
    files = [*sorted((ROOT / "data/mayaz_v1").glob("*.jsonl")), *sorted((ROOT / "data/mayaz_v1/eval").glob("*.jsonl")),
             *sorted((ROOT / "data/mayaz_v2_17m").glob("*.jsonl")),
             *sorted((ROOT / "data/gate1/suites").glob("*.jsonl"))]
    for f in files:
        for it in _jsonl(f):
            keys.add(exact_key(state_text(it["state"]), ""))
            if f.parent.name in ("mayaz_v1", "suites") and "calib" in f.name:
                near.append(state_text(it["state"]))
    jb = Path("/home/red/jevbench-src/datasets/public")
    for f in sorted(jb.glob("*.jsonl")):
        for r in _jsonl(f):
            s = r["state"] if isinstance(r["state"], str) else json.dumps(r["state"])
            keys.add(exact_key(s, ""))
            near.append(s)
    return keys, near


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "data/proxy_dev"))
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    builders = {"intent": intent, "routing": routing, "extraction": extraction, "fact": fact, "adequacy": adequacy,
                "ordinal": ordinal, "nli": nli, "multi_hop_long": multi_hop_long}
    keys, near_texts = protected_keys()
    near_sigs = np.stack([minhash_signature(t) for t in near_texts])
    report = {"label": "MayaZ V2 proxy dev (aggregates only)", "salt": SALT, "seed": a.seed, "licences": LICENCES,
              "revisions": {h: _rev(h) for h in ("mteb/amazon_massive_intent", "mteb/amazon_massive_scenario",
                                                 "clinc/clinc_oos", "rajpurkar/squad", "google/boolq",
                                                 "nvidia/HelpSteer2", "SetFit/amazon_reviews_multi_en",
                                                 "alisawuffles/WANLI")},
              "musique_zip_sha256": hashlib.sha256((RAW / "musique/musique_v1.0.zip").read_bytes()).hexdigest(),
              "families": {}}
    items = []
    for fam, build in builders.items():
        rng = random.Random(f"{SALT}|{a.seed}|{fam}")
        pool = build(rng)
        seen, kept, drop_exact, drop_near, drop_invalid = set(), [], 0, 0, 0
        rng.shuffle(pool)
        for it in pool:
            st = state_text(it["state"])
            k = exact_key(st, "")
            if k in keys or k in seen:
                drop_exact += 1
                continue
            if validate_item(it):
                drop_invalid += 1
                continue
            sig = minhash_signature(st)
            if float((near_sigs == sig).mean(1).max()) >= NEAR_DUP:
                drop_near += 1
                continue
            seen.add(k)
            kept.append(it)
            if len(kept) >= ALLOC[fam]:
                break
        report["families"][fam] = {"jev_family": JEV_FAMILY[fam], "pool": len(pool), "kept": len(kept),
                                   "dropped_exact_overlap": drop_exact, "dropped_near_duplicate": drop_near,
                                   "dropped_invalid": drop_invalid}
        items += kept
    halves = defaultdict(list)
    for it in items:
        h = int(hashlib.sha256(f"{SALT}|{it['group']}".encode()).hexdigest(), 16) % 2
        it["meta"]["half"] = "AB"[h]
        halves["AB"[h]].append(it)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for h, xs in sorted(halves.items()):
        p = out / f"proxy_dev_{h}.jsonl"
        p.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in xs))
        report[f"half_{h}"] = {"n": len(xs), "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
                               "by_family": dict(Counter(x["meta"]["family"] for x in xs)),
                               "by_type": dict(Counter(x["type"] for x in xs))}
    report["n"] = len(items)
    report["gaps"] = ["temporal_numeric", "probability", "tradeoff", "ambiguous", "trap/adversarial"]
    (out / "manifest.json").write_text(json.dumps(report, indent=1))
    print(json.dumps({k: v for k, v in report.items() if k in ("n", "families", "half_A", "half_B")}, indent=1))


if __name__ == "__main__":
    main()
