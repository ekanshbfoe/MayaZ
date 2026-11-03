"""32M Generation 4 intent block and teacher pilot fold (engineer 2026-11-03; g32-4 amendment).

Usage: python scripts/build_intent_soft.py [--mix FILE] [--out DIR]
Both sets are lines of the audited train_r10_mix100k intent32 block (its protected-set scan applies; no new rows):
Banking77 / CLINC150 / MASSIVE only (MTOP left out: its keys interfered with SNIPS, Fable G2-6), K <= 26 (one
letter per option). Items are ranked by a salted hash of their group; per source the first 200 groups form the pilot
fold (teacher gate only, never trained on) and the next groups the block (1,334 / 1,333 / 1,333 = 4,000), one item per
group, so fold and block share no group. Targets are left as built (gold-smoothed); teacher targets are applied later.
fold2 (gate v2 confirmation, 2026-11-04): the next 200 groups per source after the block, disjoint from both; adding
it leaves block and fold byte-identical. Writes OUT/block.jsonl, OUT/fold.jsonl, OUT/fold2.jsonl, OUT/report.json.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SALT = "mayaz-g32-4-intent-2026-11"
SOURCES = ("banking77", "clinc150", "massive")
K_MAX = 26
FOLD_PER_SOURCE = 200
BLOCK = 4000


def split(items: list[dict], fold_per_source: int = FOLD_PER_SOURCE, block: int = BLOCK
          ) -> tuple[list[dict], list[dict], list[dict]]:
    pool = [it for it in items if it["meta"].get("block") == "intent32" and it["source"] in SOURCES
            and len(it["options"]) <= K_MAX]
    rank = lambda it: hashlib.sha256(f"{SALT}|{it['group']}|{it['id']}".encode()).hexdigest()  # noqa: E731
    fold, blk, fold2 = [], [], []
    per = [block // len(SOURCES) + (i < block % len(SOURCES)) for i in range(len(SOURCES))]
    for src, n_block in zip(SOURCES, per, strict=True):
        seen, picked = set(), []
        for it in sorted((it for it in pool if it["source"] == src), key=rank):
            if it["group"] not in seen:
                seen.add(it["group"])
                picked.append(it)
        if len(picked) < 2 * fold_per_source + n_block:
            raise SystemExit(f"{src}: {len(picked)} groups < {2 * fold_per_source + n_block}")
        fold += picked[:fold_per_source]
        fold2 += picked[fold_per_source + n_block:2 * fold_per_source + n_block]
        blk += [{**it, "meta": {**it["meta"], "block": "intent_soft"}}
                for it in picked[fold_per_source:fold_per_source + n_block]]
    return blk, fold, fold2


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mix", default=str(ROOT / "runs/cpujob_32_mix32_r9b/mix32/train_r10_mix100k.jsonl"))
    ap.add_argument("--out", default=str(ROOT / "data/mayaz_v2_32m/intent_soft"))
    a = ap.parse_args()
    items = [json.loads(x) for x in open(a.mix, encoding="utf-8")]
    blk, fold, fold2 = split(items)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    sets = (("block", blk), ("fold", fold), ("fold2", fold2))
    for name, xs in sets:
        (out / f"{name}.jsonl").write_text("".join(json.dumps(it, ensure_ascii=False) + "\n" for it in xs))
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()  # noqa: E731
    rep = {"derived_from": {"file": Path(a.mix).name, "sha256": sha(Path(a.mix))},
           **{name: {"items": len(xs), "sha256": sha(out / f"{name}.jsonl"),
                     "by_source": dict(Counter(it["source"] for it in xs)),
                     "by_k": dict(sorted(Counter(len(it["options"]) for it in xs).items())),
                     "labels": len({(it["source"], it["gold"]) for it in xs})} for name, xs in sets},
           "shared_groups": len({it["group"] for it in blk} & {it["group"] for it in fold}),
           "shared_groups_fold2": len({it["group"] for it in fold2} & ({it["group"] for it in blk}
                                                                       | {it["group"] for it in fold})),
           "scan": "lines of train_r10_mix100k intent32 (doc/runs/scan_train_r10_mix100k.json applies)"}
    (out / "report.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps({k: rep[k] for k in ("block", "fold", "fold2", "shared_groups", "shared_groups_fold2")}, indent=1))


if __name__ == "__main__":
    main()
