"""Fable B11 / Q8: near-duplicate scan of a training file against every protected evaluation set (aggregates only).
Runs on a Kaggle CPU kernel only (engineer rule 2026-10-19; kaggle/cpujob).

Usage: python scripts/scan_train_overlap.py --train data/mayaz_v2_17m/train_r6_kd.jsonl --jevbench DIR
           [--extra NAME=PATH ...] --out OUT.json
Per protected set and per training block: items whose state matches exactly (normalised), shares a >= 20-char line
segment (mayaz.teachers.rows.segment_keys, the Phase 1b exclusion key), or is a MinHash near-duplicate (Jaccard
estimate >= 0.6, the proxy build's threshold). Calib-holdout is not scanned (sealed until Phase 6). No item text or
id is written: counts only, plus the share of each block.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from mayaz.data.dedupe import exact_key, minhash_signature
from mayaz.teachers.rows import segment_keys
from mayaz.text import state_text

ROOT = Path(__file__).resolve().parents[1]
NEAR_DUP = 0.6


def _state(r: dict) -> str:
    s = r["state"]
    return state_text(s) if isinstance(s, (str, list)) else json.dumps(s)


def _rows(paths: list[Path]):
    for p in paths:
        for x in open(p):
            if x.strip():
                yield json.loads(x)


def protected(jevbench: Path, extra: dict[str, Path]) -> dict[str, list[Path]]:
    v1 = ROOT / "data/mayaz_v1"
    sets = {"gate1": sorted((ROOT / "data/gate1/suites").glob("*.jsonl")),
            "proxy_dev": sorted((ROOT / "data/proxy_dev").glob("proxy_dev_*.jsonl")),
            "v1_calib_dev": [v1 / "calib_dev.jsonl"], "v2_calib_dev": [ROOT / "data/mayaz_v2_17m/calib_dev.jsonl"],
            "v1_test": [v1 / "test.jsonl"], "v1_eval": sorted((v1 / "eval").glob("*.jsonl")),
            # Fable Phase 1 audit P1-1: the 17M calib-holdout and the pre-split calib it came from
            "v1_calib_holdout": [v1 / "calib_holdout.jsonl"], "v1_calib": [v1 / "calib.jsonl"],
            "jevbench_public": sorted((jevbench / "datasets/public").glob("*.jsonl"))}
    for name, p in extra.items():
        sets[name] = sorted(p.glob("*.jsonl")) if p.is_dir() else [p]
    return sets


def index(paths: list[Path]) -> tuple[set[str], set[str], np.ndarray]:
    keys, segs, sigs = set(), set(), []
    for r in _rows(paths):
        st = _state(r)
        keys.add(exact_key(st, ""))
        segs |= segment_keys(st)
        sigs.append(minhash_signature(st))
    return keys, segs, np.stack(sigs) if sigs else np.zeros((0, 1), dtype=np.uint64)


def scan(train: list[dict], sets: dict[str, tuple[set[str], set[str], np.ndarray]]) -> dict:
    by_block = Counter(it.get("meta", {}).get("block", "?") for it in train)
    hits: dict[str, dict[str, Counter]] = {n: defaultdict(Counter) for n in sets}
    for it in train:
        st = _state(it)
        b = it.get("meta", {}).get("block", "?")
        k, seg, sig = exact_key(st, ""), segment_keys(st), minhash_signature(st)
        for name, (keys, segs, sigs) in sets.items():
            if k in keys:
                hits[name][b]["exact"] += 1
            if not seg.isdisjoint(segs):
                hits[name][b]["segment"] += 1
            if len(sigs) and float((sigs == sig).mean(1).max()) >= NEAR_DUP:
                hits[name][b]["near"] += 1
    out, ms = {}, ("exact", "segment", "near")
    for name, blocks in hits.items():
        tot = Counter()
        for c in blocks.values():
            tot.update(c)
        out[name] = {"total": {m: tot[m] for m in ms},
                     "by_block": {b: {m: c[m] for m in ms} for b, c in sorted(blocks.items())},
                     "share_by_block": {b: {m: round(c[m] / by_block[b], 4) for m in ms}
                                        for b, c in sorted(blocks.items())}}
    return {"train_items": len(train), "train_by_block": dict(sorted(by_block.items())), "sets": out}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--jevbench", required=True)
    ap.add_argument("--extra", action="append", default=[], help="NAME=PATH (file or folder of .jsonl)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    extra = dict(e.split("=", 1) for e in a.extra)
    sets = {n: index(ps) for n, ps in protected(Path(a.jevbench), {k: Path(v) for k, v in extra.items()}).items()}
    train = list(_rows([Path(a.train)]))
    res = {"label": "train vs protected sets, aggregates only (Fable B11/Q8)", "train": a.train,
           "near_dup_threshold": NEAR_DUP, "set_sizes": {n: len(s[2]) for n, s in sets.items()}, **scan(train, sets)}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1))
    print(json.dumps({n: v["total"] for n, v in res["sets"].items()}, indent=1))


if __name__ == "__main__":
    main()
