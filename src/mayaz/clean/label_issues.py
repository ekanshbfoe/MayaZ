"""Out-of-fold label cleaning (V2.3): Cleanlab per source, confusion pairs and the relabel selection.

Input records are lines of oof_rows.jsonl: {row_id, source, keys, gold, pred} where pred is the out-of-fold
student's distribution over the probe's option keys. Cleanlab needs one fixed label set per source, so each row is
expanded to the source's label union; labels missing from a probe (sets above 64 options) get FLOOR, then the row
is renormalised.

Selection priority is a rank-average of: Cleanlab flag, Cleanlab label quality, out-of-fold margin, Kev-4B
disagreement with low Kev confidence, and membership of the source's most confused (gold, predicted) pairs.
"""
from __future__ import annotations

from collections import Counter, defaultdict

import numpy as np
from cleanlab.filter import find_label_issues
from cleanlab.rank import get_label_quality_scores

FLOOR = 1e-3
LOW_MARGIN = 0.2
TOP_PAIRS = 20


def source_matrix(rows: list[dict]) -> tuple[list[str], np.ndarray, np.ndarray]:
    keys = sorted({k for r in rows for k in r["keys"]} | {r["gold"] for r in rows})
    col = {k: i for i, k in enumerate(keys)}
    P = np.full((len(rows), len(keys)), FLOOR)
    for i, r in enumerate(rows):
        P[i, [col[k] for k in r["keys"]]] = r["pred"]
    P /= P.sum(1, keepdims=True)
    return keys, np.array([col[r["gold"]] for r in rows]), P


def find_issues(rows: list[dict]) -> list[dict]:
    by_src: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_src[r["source"]].append(r)
    out = []
    for src, rs in sorted(by_src.items()):
        keys, labels, P = source_matrix(rs)
        present = np.unique(labels)
        if len(present) < 2:
            issue = np.zeros(len(rs), bool)
        else:  # cleanlab wants contiguous class ids: restrict columns to the labels that occur, renormalise
            remap = {c: i for i, c in enumerate(present)}
            Pc = P[:, present] / P[:, present].sum(1, keepdims=True)
            issue = find_label_issues(np.array([remap[c] for c in labels]), Pc, filter_by="prune_by_noise_rate",
                                      n_jobs=1)
        quality = get_label_quality_scores(labels, P) if P.shape[1] > 1 else np.ones(len(rs))
        for i, r in enumerate(rs):
            top2 = np.sort(P[i])[-2:]
            out.append({"row_id": r["row_id"], "source": src, "gold": r["gold"],
                        "pred_top": keys[int(P[i].argmax())], "p_gold": float(P[i, labels[i]]),
                        "margin": float(top2[1] - top2[0]), "quality": float(quality[i]), "issue": bool(issue[i])})
    return out


def confusion_pairs(recs: list[dict], top: int = TOP_PAIRS) -> dict[str, list[tuple[tuple[str, str], int]]]:
    c: dict[str, Counter] = defaultdict(Counter)
    for r in recs:
        if r["pred_top"] != r["gold"]:
            c[r["source"]][(r["gold"], r["pred_top"])] += 1
    return {s: cnt.most_common(top) for s, cnt in c.items()}


def _rank01(x: np.ndarray) -> np.ndarray:
    """Rank in [0, 1], 1 = largest value (ties share the mean rank)."""
    order = x.argsort(kind="stable")
    r = np.empty(len(x))
    r[order] = np.arange(len(x))
    for v in np.unique(x):  # average tied ranks
        m = x == v
        r[m] = r[m].mean()
    return r / max(1, len(x) - 1)


def select_rows(recs: list[dict], teacher: dict[str, dict], quota: int, source_cap: float = 0.5,
                min_per_label: dict[str, int] | None = None, top_pairs: int = TOP_PAIRS) -> list[dict]:
    """teacher[row_id] = {"disputed": bool, "max_p": float}. Returns the selected records, highest priority first,
    each with "priority" and "reasons"."""
    pairs = {s: {p for p, _ in v} for s, v in confusion_pairs(recs, top_pairs).items()}
    flag = np.array([r["issue"] for r in recs], float)
    quality = np.array([r["quality"] for r in recs])
    margin = np.array([r["margin"] if r["pred_top"] == r["gold"] else -r["margin"] for r in recs])
    t = [teacher.get(r["row_id"], {"disputed": False, "max_p": 1.0}) for r in recs]
    kev = np.array([float(x["disputed"]) * (2 - x["max_p"]) for x in t])
    pair = np.array([float((r["gold"], r["pred_top"]) in pairs.get(r["source"], set())) for r in recs])
    prio = (_rank01(flag) + _rank01(-quality) + _rank01(-margin) + _rank01(kev) + _rank01(pair)) / 5
    order = np.argsort(-prio, kind="stable")
    n_src = Counter(r["source"] for r in recs)
    cap = {s: max(1, int(source_cap * n)) for s, n in n_src.items()}
    taken: set[int] = set()
    used: Counter = Counter()

    def take(i: int, extra: str | None = None) -> None:
        taken.add(i)
        used[recs[i]["source"]] += 1
        if extra:
            reasons_extra[i] = extra

    reasons_extra: dict[int, str] = {}
    for src, k in (min_per_label or {}).items():  # coverage: k best rows per (source, gold label) cell
        cells: Counter = Counter()
        for i in order:
            r = recs[i]
            if r["source"] == src and cells[r["gold"]] < k and len(taken) < quota:
                cells[r["gold"]] += 1
                take(int(i), "coverage")
    for i in order:
        if len(taken) >= quota:
            break
        if int(i) not in taken and used[recs[i]["source"]] < cap[recs[i]["source"]]:
            take(int(i))
    out = []
    for i in sorted(taken, key=lambda j: -prio[j]):
        r, x = recs[i], t[i]
        reasons = [name for name, on in (("cleanlab", r["issue"]), ("low_margin", abs(margin[i]) < LOW_MARGIN),
                                         ("oof_wrong", r["pred_top"] != r["gold"]), ("kev_disputed", x["disputed"]),
                                         ("confused_pair", pair[i] > 0)) if on]
        if i in reasons_extra:
            reasons.append(reasons_extra[i])
        out.append({**r, "priority": float(prio[i]), "reasons": reasons})
    return out
