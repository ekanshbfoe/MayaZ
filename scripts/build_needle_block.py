"""Fable C3 / engineer decision 2026-10-20: the data-side needle block - "needle-in-filler" views of base items, each
placed so the whole needle lies inside the 512-position window the model reads.
Runs on a Kaggle CPU kernel only (engineer rule 2026-10-19; kaggle/cpujob, job "needle").

Usage: python scripts/build_needle_block.py --train data/mayaz_v2_17m/train_r6_kd.jsonl --n 2500 --out DIR
A needle is a base-block item with a string state of 8-60 words (choice or noul; the Gate 1 needle shape). Its view
hides the state, unchanged, among other base items' states (the filler: dbpedia14 / cfpb rows of the training pool,
as the Gate 1 suite uses those sources from calib-dev; never calib-dev or any evaluation file) totalling 600 / 1,200 /
2,400 words, at a depth drawn so that the needle's tokens fall inside the state tokens the default render (512
positions, head only) keeps; the view is rendered and checked. Question, options, target, gold and group are the
original's (the KD noise views' precedent: the teacher never saw the filler), id `<id>/needle`, meta.block "needle",
meta.view_of the original. At most one view per group. Writes DIR/train_r7_needle.jsonl (train_r6_kd byte-identical,
the views appended; the loader permutes per epoch), DIR/report_train_r7_needle.json and DIR/needle_manifest.json
(aggregates only). Size: added on top of the 51,089 items (engineer override 2026-10-20), so every other item equals
g14's and g14 is the attribution control.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import Counter
from pathlib import Path

import numpy as np

from mayaz.model.render import DEFAULT_RENDER, TextEncoder, render_item

SALT = "mayaz-v2-needle-2026-10"
FILLER_SOURCES = ("dbpedia14", "cfpb")
FILLER_WORDS = (600, 1200, 2400)
NEEDLE_WORDS = (8, 60)
MARGIN = 8  # tokens kept free after the needle inside the window


def needle_ok(it: dict) -> bool:
    s = it.get("state")
    return (it.get("meta", {}).get("block") == "base" and isinstance(s, str) and it["type"] in ("choice", "noul")
            and NEEDLE_WORDS[0] <= len(s.split()) <= NEEDLE_WORDS[1])


def inside(view: dict, needle: str, tok: TextEncoder) -> bool:
    """The needle's inner tokens appear whole in the state tokens the default render keeps (the judge's rule)."""
    nd = tok.ids(needle)[1:-1]
    r = render_item(view, tok, DEFAULT_RENDER)
    kept, n = r.input_ids[1:1 + r.state_len], len(nd)
    return n > 0 and any(kept[i:i + n] == nd for i in range(len(kept) - n + 1))


def make_view(it: dict, filler: list[str], words: int, tok: TextEncoder) -> dict | None:
    """One view of item it, or None when no depth puts the needle inside the window."""
    r = random.Random(f"{SALT}|{it['id']}")
    text: list[str] = []
    while sum(len(t.split()) for t in text) < words:
        text.append(filler[r.randrange(len(filler))])
    budget = render_item({**it, "state": "\n\n".join(text)}, tok, DEFAULT_RENDER).state_len
    need = len(tok.ids(it["state"]))
    before, room = 0, []
    for cut in range(len(text) + 1):  # cut = paragraphs before the needle
        if before + need + MARGIN > budget:
            break
        room.append(cut)
        if cut < len(text):
            before += len(tok.ids(text[cut])) + 1
    r.shuffle(room)
    for cut in room:
        view = {**it, "id": f"{it['id']}/needle", "state": "\n\n".join([*text[:cut], it["state"], *text[cut:]]),
                "meta": {**it["meta"], "block": "needle", "view_of": it["id"], "filler_words": words,
                         "needle_words": len(it["state"].split()), "depth": round(cut / max(1, len(text)), 3)}}
        if inside(view, it["state"], tok):
            return view
    return None


def build(items: list[dict], n: int, tok: TextEncoder, min_filler: int = 500) -> tuple[list[dict], dict]:
    base = [it for it in items if it.get("meta", {}).get("block") == "base" and isinstance(it.get("state"), str)]
    filler = [it["state"] for it in base if it["source"] in FILLER_SOURCES]
    if len(filler) < min_filler:
        raise SystemExit(f"only {len(filler)} filler states from {FILLER_SOURCES} in the base block")
    cands = sorted((it for it in items if needle_ok(it)), key=lambda x: x["id"])
    random.Random(SALT).shuffle(cands)
    views, groups, misses = [], set(), 0
    for it in cands:
        if len(views) >= n:
            break
        if it["group"] in groups:
            continue
        v = make_view(it, filler, FILLER_WORDS[len(views) % len(FILLER_WORDS)], tok)
        if v is None:
            misses += 1
            continue
        views.append(v)
        groups.add(it["group"])
    if len(views) < n:
        raise SystemExit(f"only {len(views)} views from {len(cands)} candidates")
    lens = np.array([len(tok.ids(v["state"])) for v in views])
    rep = {"views": len(views), "candidates": len(cands), "no_depth_fits": misses, "filler_states": len(filler),
           "filler_sources": list(FILLER_SOURCES),
           "by_type": dict(Counter(v["type"] for v in views)), "by_source": dict(Counter(v["source"] for v in views)),
           "by_filler_words": dict(Counter(v["meta"]["filler_words"] for v in views)),
           "by_gold": dict(Counter(str(v["gold"]) for v in views)),
           "depth_quartiles": [float(x) for x in np.quantile([v["meta"]["depth"] for v in views], [.25, .5, .75])],
           "state_tokens_quartiles": [int(x) for x in np.quantile(lens, [.25, .5, .75])],
           "needle_words_quartiles": [int(x) for x in np.quantile([v["meta"]["needle_words"] for v in views],
                                                                  [.25, .5, .75])]}
    return views, rep


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default="data/mayaz_v2_17m/train_r6_kd.jsonl")
    ap.add_argument("--n", type=int, default=2500)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    src, out = Path(a.train), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    lines = [x for x in open(src) if x.strip()]
    items = [json.loads(x) for x in lines]
    if len({it["id"] for it in items}) != len(items):
        raise SystemExit("duplicate ids in the source mix")
    views, rep = build(items, a.n, TextEncoder())
    ids = {it["id"] for it in items}
    if any(v["id"] in ids for v in views):
        raise SystemExit("a view id collides with a training id")
    dst = out / "train_r7_needle.jsonl"
    with open(dst, "w") as f:
        f.writelines(lines)
        for v in views:
            f.write(json.dumps(v) + "\n")
    by_block = Counter(it["meta"]["block"] for it in items) + Counter(v["meta"]["block"] for v in views)
    report = {"file": dst.name, "sha256": sha256(dst), "built_from": src.name, "built_from_sha256": sha256(src),
              "added_by_block": {"needle": len(views)}, "by_block": dict(by_block),
              "note": "train_r6_kd byte-identical plus needle-in-filler views of base items inside the 512 window "
                      "(Fable C3); added on top of the cap, engineer override 2026-10-20", "needle": rep}
    (out / "report_train_r7_needle.json").write_text(json.dumps(report, indent=1))
    (out / "needle_manifest.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps({k: report[k] for k in ("file", "sha256", "by_block")}, indent=1), json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
