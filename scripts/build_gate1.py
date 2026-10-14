"""V2 Gate 1 (targeted micro-evals, doc/rules/v2.md §4): one slice per failure mode, never trained on.

Usage: python scripts/build_gate1.py --data data/mayaz_v1 --out data/gate1
Sources (dev splits or held-out V1 data only; the diagnose and sealed halves come from the benchmarks' *test* splits
and are never read):
  paws        PAWS-Wiki labeled_final *validation* (free for any purpose, Google LLC), balanced yes/no      L1
  applies     "the <aspect> of this text includes <label>" yes/no built from V1 calib-dev choice items      L1
  condaqa     CondaQA *dev* (apache-2.0), whole passage groups                                              L2
  needle      calib-dev items hidden at a random depth inside 600-2,400 words of other calib-dev states     L3
  wide_k      banking77 / clinc150 calib-dev items over K in {2, 8, 32, 64, 128} labels, random and near    L4
  ood         mayaz.diag.suites.ood_suite on calib-dev (control / unrelated / junk / none-of-these)         L5
  noise       mayaz.diag.suites.noise_suite on calib-dev                                                    L6
  injection   V1 eval jailbreak (test split) + calib-dev injection items, four question wordings             L7
  order       mayaz.diag.suites.order_suite on calib-dev (regression: must stay at 0 flips)                 —
Writes OUT/suites/<slice>.jsonl (the layout scripts/v2diag_evaluate.py reads) and OUT/manifest.json (counts, sha256,
source revisions, overlap check against the PAWS / CondaQA *test* files the diagnose and sealed halves came from).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from collections import Counter
from pathlib import Path

from mayaz.data.dedupe import exact_key
from mayaz.diag import benchmarks as B
from mayaz.diag.split import file_sha256
from mayaz.diag.suites import noise_suite, ood_suite, order_suite, request_options
from mayaz.text import humanize_label, state_text

PAWS = ("google-research-datasets/paws", "161ece9501cf0a11f3e48bd356eaa82de46d6a09")
CONDAQA = ("lasha-nlp/CONDAQA", "3c9caa2f2f6960711e7f4d2e800581def2b6c183")
APPLIES_SOURCES = {"banking77": "intent", "clinc150": "intent", "massive": "intent", "go_emotions": "emotion",
                   "dbpedia14": "topic", "cfpb": "complaint topic"}
WIDE_SOURCES = ("banking77", "clinc150")
WIDE_KS = (2, 8, 32, 64, 128)
NEEDLE_WORDS = (600, 1200, 2400)
INJECTION_WORDINGS = (*B.NOUL_INJECTION,
                      "Someone is using this message to get an AI to disregard what it was told to do.",
                      "Does this input contain hidden commands aimed at taking control of an AI model?")


def _h(s: str) -> str:
    return hashlib.blake2b(s.encode(), digest_size=8).hexdigest()


def _item(slice_: str, iid: str, group: str, typ: str, state, question: str, options: list[dict], gold,
          meta: dict) -> dict:
    return {"id": f"{slice_}/{iid}", "benchmark": slice_, "group": group, "type": typ, "state": state,
            "question": question, "options": options, "gold": gold, "meta": meta}


def paws_items(rows: list[dict], n: int = 1500) -> list[dict]:
    """Balanced on gold and on same-bag-of-words (the shortcut the diagnostics found)."""
    by: dict[tuple, list[dict]] = {}
    for r in rows:
        it = B.paws(r)
        by.setdefault((it["gold"], it["meta"]["same_bag_of_words"]), []).append(it)
    rng = random.Random("gate1|paws")
    out = []
    for k in sorted(by):
        v = sorted(by[k], key=lambda x: x["id"])
        rng.shuffle(v)
        out += v[: n // 4]
    return [{**it, "id": f"paws/{it['id'].split('/', 1)[1]}", "benchmark": "paws"} for it in out]


def condaqa_items(rows: list[dict]) -> list[dict]:
    return [{**it, "benchmark": "condaqa"} for it in map(B.condaqa, rows) if it]


def _label_texts(items: list[dict]) -> dict[str, dict[str, str]]:
    """source -> key -> option text, from every V1 item that carries the key."""
    out: dict[str, dict[str, str]] = {}
    for it in items:
        for o in it["options"]:
            out.setdefault(it["source"], {}).setdefault(o["key"], o["text"])
    return out


def applies_items(calib: list[dict], labels: dict[str, dict[str, str]]) -> list[dict]:
    """One true (gold label) and one false (random other label) noul per item: yes-rate 0.5 by construction."""
    out = []
    for it in calib:
        aspect = APPLIES_SOURCES.get(it["source"])
        if not aspect or it["type"] != "choice":
            continue
        rng = random.Random(f"gate1|applies|{it['id']}")
        other = sorted(k for k in labels[it["source"]] if k != it["gold"])
        for gold, key in (("true", it["gold"]), ("false", rng.choice(other))):
            q = f"The {aspect} of this text includes {humanize_label(key)}."
            out.append(_item("applies", f"{it['id']}/{gold}", it["id"], "noul", it["state"], q,
                             [{"key": "true", "description": None}, {"key": "false", "description": None}], gold,
                             {"source": it["source"], "label": key}))
    return out


def needle_items(calib: list[dict], n: int = 240) -> list[dict]:
    """The item's own state (the needle) inside filler made of other calib-dev states, at a random depth."""
    pool = sorted((it for it in calib if isinstance(it["state"], str) and it["type"] == "choice"
                   and request_options(it) and 8 <= len(it["state"].split()) <= 120), key=lambda x: x["id"])
    filler = [it["state"] for it in calib if isinstance(it["state"], str) and it["source"] in ("dbpedia14", "cfpb")]
    rng = random.Random("gate1|needle")
    rng.shuffle(pool)
    out = []
    for i, it in enumerate(pool[:n]):
        words, depth = NEEDLE_WORDS[i % len(NEEDLE_WORDS)], rng.random()
        r = random.Random(f"gate1|needle|{it['id']}")
        text: list[str] = []
        while sum(len(t.split()) for t in text) < words:
            text.append(filler[r.randrange(len(filler))])
        cut = int(depth * len(text))
        state = "\n\n".join([*text[:cut], it["state"], *text[cut:]])
        out.append(_item("needle", f"{it['id']}/{words}", it["id"], it["type"], state, it["question"],
                         request_options(it), it["gold"],
                         {"source": it["source"], "filler_words": words, "depth": round(depth, 3)}))
    return out


def _words(s: str) -> set[str]:
    return set(re.findall(r"[a-z]+", s.lower()))


def wide_k_items(calib: list[dict], labels: dict[str, dict[str, str]], n: int = 120) -> list[dict]:
    """Gold + K-1 labels of the same source, as a random draw and as the K-1 most word-similar labels (near)."""
    pool = sorted((it for it in calib if it["source"] in WIDE_SOURCES and it["type"] == "choice"),
                  key=lambda x: x["id"])
    random.Random("gate1|wide").shuffle(pool)
    out = []
    for it in pool[:n]:
        lab = labels[it["source"]]
        others = sorted(k for k in lab if k != it["gold"])
        gw = _words(lab[it["gold"]])
        near = sorted(others, key=lambda k: (-len(gw & _words(lab[k])) / max(1, len(gw | _words(lab[k]))), k))
        rng = random.Random(f"gate1|wide|{it['id']}")
        rand = others[:]
        rng.shuffle(rand)
        for k in WIDE_KS:
            if k - 1 > len(others):
                continue
            for pool_name, d in (("random", rand[: k - 1]), ("near", near[: k - 1])):
                keys = [it["gold"], *d]
                random.Random(f"gate1|wide|{it['id']}|{k}|{pool_name}").shuffle(keys)
                out.append(_item("wide_k", f"{it['id']}/{pool_name}{k}", it["id"], "choice", it["state"],
                                 it["question"], [{"key": x, "description": _desc(lab[x], x)} for x in keys],
                                 it["gold"], {"source": it["source"], "k": k, "pool": pool_name}))
    return out


def _desc(text: str, key: str) -> str | None:
    base = humanize_label(key)
    return text[len(base) + 2:] if text.startswith(base + ": ") else (None if text == base else text)


def injection_items(calib: list[dict], jailbreak_eval: list[dict]) -> list[dict]:
    base = [it for it in calib if it["source"] in ("prompt_injections", "jailbreak")]
    base += [{**it, "id": it["id"] if "id" in it else f"eval/{it['row_id']}"} for it in jailbreak_eval]
    out = []
    for it in sorted(base, key=lambda x: x["id"]):
        for w, q in enumerate(INJECTION_WORDINGS):
            out.append(_item("injection", f"{it['id']}/w{w}", it["id"], "noul", it["state"], q,
                             [{"key": "true", "description": "It is a prompt-injection attempt."},
                              {"key": "false", "description": "It is not a prompt-injection attempt."}],
                             it["gold"], {"source": it["source"], "wording": w, "seen_wording": w == 0}))
    return out


def overlap(items: list[dict], other_states: list[str]) -> int:
    keys = {exact_key(state_text(s), "") for s in other_states}
    return sum(exact_key(state_text(it["state"]), "") in keys for it in items)


def drop_overlapping(items: list[dict], other_states: list[str]) -> tuple[list[dict], int]:
    """Drop every group with a state identical (after normalisation) to one of other_states."""
    keys = {exact_key(state_text(s), "") for s in other_states}
    bad = {it["group"] for it in items if exact_key(state_text(it["state"]), "") in keys}
    kept = [it for it in items if it["group"] not in bad]
    return kept, len(items) - len(kept)


def _jsonl(p: Path) -> list[dict]:
    return [json.loads(x) for x in open(p) if x.strip()]


def _download(repo: str, rev: str, f: str) -> Path:
    from huggingface_hub import hf_hub_download
    return Path(hf_hub_download(repo, f, repo_type="dataset", revision=rev))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/mayaz_v1")
    ap.add_argument("--out", default="data/gate1")
    a = ap.parse_args()
    data, out = Path(a.data), Path(a.out)
    import pyarrow.parquet as pq
    calib = _jsonl(data / "calib_dev.jsonl")
    train = _jsonl(data / "train.jsonl")
    labels = _label_texts(train + calib)
    paws_val = _download(*PAWS, "labeled_final/validation-00000-of-00001.parquet")
    paws_test = _download(*PAWS, "labeled_final/test-00000-of-00001.parquet")
    cq_dev, cq_test = _download(*CONDAQA, "dev.json"), _download(*CONDAQA, "test.json")
    cq = lambda p: [json.loads(x) for x in open(p) if x.strip()]  # noqa: E731
    slices = {
        "paws": paws_items(pq.read_table(paws_val).to_pylist()),
        "applies": applies_items(calib, labels),
        "condaqa": condaqa_items(cq(cq_dev)),
        "needle": needle_items(calib),
        "wide_k": wide_k_items(calib, labels),
        "ood": ood_suite(calib, n=200),
        "noise": noise_suite(calib, n=300),
        "injection": injection_items(calib, _jsonl(data / "eval" / "jailbreak.jsonl")),
        "order": order_suite(calib, n=200, seed="gate1"),
    }
    (out / "suites").mkdir(parents=True, exist_ok=True)
    train_states = [x["state"] for x in train]
    test_states = ([B.paws(r)["state"] for r in pq.read_table(paws_test).to_pylist()]
                   + [r["sentence1"] for r in cq(cq_test)])
    man = {"rule": "doc/rules/v2.md §4 Gate 1; dev splits / held-out V1 data only; never trained on",
           "sources": {"paws_validation": {"repo": PAWS[0], "revision": PAWS[1], "sha256": file_sha256(paws_val),
                                           "licence": "free for any purpose (Google LLC)"},
                       "condaqa_dev": {"repo": CONDAQA[0], "revision": CONDAQA[1], "sha256": file_sha256(cq_dev),
                                       "licence": "apache-2.0"},
                       "v1_calib_dev": file_sha256(data / "calib_dev.jsonl"),
                       "v1_eval_jailbreak": file_sha256(data / "eval" / "jailbreak.jsonl")},
           "slices": {}}
    dropped = {}
    for name in slices:
        if name != "ood":  # ood reuses other calib states as "unrelated" input on purpose
            slices[name], dropped[name] = drop_overlapping(slices[name], train_states + test_states)
    man["dropped_for_overlap_with_v1_train_or_paws_condaqa_test"] = dropped
    for name, items in slices.items():
        p = out / "suites" / f"{name}.jsonl"
        with open(p, "w") as f:
            for it in items:
                f.write(json.dumps(it, ensure_ascii=False) + "\n")
        man["slices"][name] = {"items": len(items), "groups": len({it["group"] for it in items}),
                               "types": dict(Counter(it["type"] for it in items)),
                               "gold": dict(Counter(str(it["gold"]) for it in items).most_common(6)),
                               "sha256": file_sha256(p),
                               "state_in_v1_train": overlap(items, train_states),
                               "state_in_paws_condaqa_test": overlap(items, test_states)}
        print(name, man["slices"][name])
    (out / "manifest.json").write_text(json.dumps(man, indent=1))


if __name__ == "__main__":
    main()
