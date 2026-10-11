"""Row-building stage: raw parquet -> sampled, deduplicated, contamination-free canonical Rows."""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from mayaz.data.dedupe import cluster_near_duplicates, exact_key
from mayaz.data.sources import SOURCES, Row, convert, typed_decisions_rows

# Rows sampled per training source (before dedupe). typed_decisions uses every row.
TRAIN_CAPS = {
    "typed_decisions": None, "banking77": 3000, "clinc150": 2500, "massive": 2500, "go_emotions": 2000,
    "dbpedia14": 2000, "cfpb": 2000, "snli": 4000, "amazon_reviews": 4000, "boolq": 4000, "aegis": 3000,
    "prompt_injections": None, "jailbreak": None,
}
BALANCED = {"cfpb", "dbpedia14", "amazon_reviews", "aegis"}
# Items derived per row for multi-option sources (distinct buckets); everything else gets 1.
ITEMS_PER_ROW = {"banking77": 2, "clinc150": 2, "massive": 2, "go_emotions": 2, "dbpedia14": 2, "cfpb": 2}
EVAL_CAP = 2000
EVAL_FULL = {"typed_decisions", "banking77"}  # headline benchmarks are kept whole
NEAR_DUP_SKIP = {"typed_decisions"}  # templated JSON states; the card guarantees no train/test overlap


def sample_rows(rows: list[Row], cap: int | None, seed: int, balanced: bool = False) -> list[Row]:
    if cap is None or len(rows) <= cap:
        return list(rows)
    rng = np.random.default_rng(seed)
    if not balanced:
        idx = np.sort(rng.choice(len(rows), size=cap, replace=False))
        return [rows[i] for i in idx]
    by = defaultdict(list)
    for x in rows:
        by[x.gold].append(x)
    labels = sorted(by)
    per = cap // len(labels)
    out, spare = [], []
    for lab in labels:
        xs = by[lab]
        order = rng.permutation(len(xs))
        out += [xs[i] for i in order[:per]]
        spare += [xs[i] for i in order[per:]]
    if len(out) < cap and spare:
        extra = rng.choice(len(spare), size=min(cap - len(out), len(spare)), replace=False)
        out += [spare[i] for i in extra]
    return sorted(out, key=lambda x: x.row_id)


def remove_contaminated(train: list[Row], evals: list[Row], threshold: float = 0.85) -> tuple[list[Row], dict]:
    """Drop exact duplicates within train, drop train rows that near-duplicate any eval row, and merge the groups
    of near-duplicate train rows so they always land in the same split."""
    seen, uniq, exact = set(), [], 0
    eval_keys = {exact_key(e.state, e.question) for e in evals}
    for x in train:
        k = exact_key(x.state, x.question)
        if k in seen:
            exact += 1
            continue
        seen.add(k)
        uniq.append(x)
    skip = bool(uniq) and uniq[0].source in NEAR_DUP_SKIP
    if skip:
        kept = [x for x in uniq if exact_key(x.state, x.question) not in eval_keys]
        return kept, {"exact_dupes": exact, "contaminated": len(uniq) - len(kept), "merged_groups": 0}
    texts = [x.state for x in uniq] + [e.state for e in evals]
    labels = cluster_near_duplicates(texts, threshold)
    eval_clusters = set(labels[len(uniq):])
    kept, first_group, merged = [], {}, 0
    for x, c in zip(uniq, labels[: len(uniq)], strict=True):
        if c in eval_clusters:
            continue
        if c in first_group:
            x.group = first_group[c]
            merged += 1
        else:
            first_group[c] = x.group
        kept.append(x)
    return kept, {"exact_dupes": exact, "contaminated": len(uniq) - len(kept), "merged_groups": merged}


def read_rows(raw_dir: Path, name: str, split: str) -> list[Row]:
    path = raw_dir / name / f"{split}.parquet"
    table = pq.read_table(path)
    if name == "cfpb":
        table = table.select(["product", "complaint_what_happened"])
    raw = table.to_pylist()
    for i, r in enumerate(raw):
        r["_idx"] = i
    if name == "typed_decisions":
        return list(typed_decisions_rows(raw, split))
    return list(convert(name, raw, split))


def build(raw_dir: Path, seed: int = 0) -> tuple[dict[str, list[Row]], dict[str, list[Row]], dict]:
    """Return (train_rows_by_source, eval_rows_by_source, stats)."""
    train, evals, stats = {}, {}, {}
    for name, spec in SOURCES.items():
        ev = []
        if "test" in spec.splits:
            ev = read_rows(raw_dir, name, "test")
            if name not in EVAL_FULL:
                ev = sample_rows(ev, EVAL_CAP, seed, balanced=False)
            evals[name] = ev
        if spec.use != "train":
            continue
        rows = read_rows(raw_dir, name, "train")
        n_raw = len(rows)
        rows = sample_rows(rows, TRAIN_CAPS[name], seed, balanced=name in BALANCED)
        rows, s = remove_contaminated(rows, ev)
        train[name] = rows
        stats[name] = {"raw": n_raw, "kept": len(rows), "eval": len(ev), **s}
    return train, evals, stats


def assemble_items(rows_by_source: dict[str, list[Row]], teacher: dict[str, dict[str, float]], seed: int = 0
                   ) -> tuple[dict[str, list[dict]], dict]:
    """Rows + teacher distributions -> items split by group into train/calib/test."""
    from mayaz.data.items import derive_items, row_target
    from mayaz.data.split import assign_split

    splits: dict[str, list[dict]] = {"train": [], "calib": [], "test": []}
    stats = {}
    for name, rows in rows_by_source.items():
        s = {"rows": len(rows), "missing_teacher": 0, "disputed": 0, "items": 0}
        for x in rows:
            t = teacher.get(x.row_id)
            if x.gold_dist is None and t is None:
                s["missing_teacher"] += 1
                continue
            dist, src, disputed = row_target(x, t)
            s["disputed"] += disputed
            items = derive_items(x, dist, src, disputed, n_items=ITEMS_PER_ROW.get(name, 1), seed=seed)
            splits[assign_split(x.group, seed)].extend(items)
            s["items"] += len(items)
        labelled = s["rows"] - s["missing_teacher"]
        s["disputed_rate"] = s["disputed"] / labelled if labelled and name != "typed_decisions" else 0.0
        stats[name] = s
    return splits, stats
