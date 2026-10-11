"""V2.3: Cleanlab label issues on the out-of-fold probe predictions, then the relabel selection.

Usage: python scripts/clean_select.py --oof runs/oof --work data/mayaz_v2_work [--quota 8000]
Outputs: <work>/label_issues.jsonl (every probe row), <work>/relabel_selection.jsonl (selected rows, priority order),
<work>/spot_check.jsonl (50 flagged rows with text, for manual review), doc/CLEAN_REPORT_v2.md (aggregates only).
"""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from mayaz.clean.label_issues import confusion_pairs, find_issues, select_rows

ROOT = Path(__file__).resolve().parents[1]
# coverage floor: at least k selected rows per gold label in the subjective sources
MIN_PER_LABEL = {"go_emotions": 3, "amazon_reviews": 5}


def _jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in open(path) if line.strip()]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--oof", default="runs/oof")
    ap.add_argument("--work", default="data/mayaz_v2_work")
    ap.add_argument("--teacher", default="data/interim/teacher/full/teacher_full.jsonl")
    ap.add_argument("--quota", type=int, default=8000)
    ap.add_argument("--source-cap", type=float, default=0.5)
    ap.add_argument("--report", default="doc/CLEAN_REPORT_v2.md")
    a = ap.parse_args()
    oof, work = ROOT / a.oof, ROOT / a.work
    rows = _jsonl(oof / "oof_rows.jsonl")
    if len({r["row_id"] for r in rows}) != len(rows):
        raise ValueError("duplicate row_id in oof_rows.jsonl")
    recs = find_issues(rows)
    gold = {r["row_id"]: r["gold"] for r in rows}
    teacher = {}
    for t in _jsonl(ROOT / a.teacher):
        if t["row_id"] in gold:
            p = t["probs"]
            teacher[t["row_id"]] = {"disputed": max(p, key=p.get) != gold[t["row_id"]], "max_p": max(p.values())}
    sel = select_rows(recs, teacher, a.quota, a.source_cap, MIN_PER_LABEL)

    with open(work / "label_issues.jsonl", "w") as f:
        for r in recs:
            f.write(json.dumps({**r, **teacher.get(r["row_id"], {})}) + "\n")
    with open(work / "relabel_selection.jsonl", "w") as f:
        for r in sel:
            f.write(json.dumps(r) + "\n")
    probes = {p["meta"]["row_id"]: p for p in _jsonl(work / "oof_probe.jsonl")}
    flagged = [r for r in recs if r["issue"]]
    rng = np.random.default_rng(0)
    spot = [flagged[i] for i in rng.choice(len(flagged), size=min(50, len(flagged)), replace=False)]
    with open(work / "spot_check.jsonl", "w") as f:
        for r in spot:
            p = probes[r["row_id"]]
            f.write(json.dumps({**r, "state": p["state"], "question": p["question"],
                                "gold_text": next(o["text"] for o in p["options"] if o["key"] == r["gold"]),
                                "pred_text": next((o["text"] for o in p["options"] if o["key"] == r["pred_top"]),
                                                  r["pred_top"])}, ensure_ascii=False) + "\n")

    by = defaultdict(list)
    for r in recs:
        by[r["source"]].append(r)
    sel_src = Counter(r["source"] for r in sel)
    reasons = Counter(x for r in sel for x in r["reasons"])
    lines = ["# Clean report v2 (V2.3)", "",
             f"Out-of-fold probe rows: {len(recs):,} (5 folds; typed_decisions excluded). Cleanlab "
             f"`find_label_issues(filter_by=\"prune_by_noise_rate\")` per source on the full-label matrix.",
             f"Relabel selection: {len(sel):,} rows (quota {a.quota:,}, per-source cap {a.source_cap:.0%}, coverage "
             f"floor {MIN_PER_LABEL}).", "",
             "| source | rows | OOF acc | Kev disputed | Cleanlab flagged | selected |", "|---|---|---|---|---|---|"]
    for s, rs in sorted(by.items()):
        acc = np.mean([r["pred_top"] == r["gold"] for r in rs])
        disp = np.mean([teacher.get(r["row_id"], {}).get("disputed", False) for r in rs])
        fl = np.mean([r["issue"] for r in rs])
        lines.append(f"| {s} | {len(rs):,} | {acc:.3f} | {disp:.3f} | {fl:.3f} | {sel_src[s]:,} |")
    tot_acc = np.mean([r["pred_top"] == r["gold"] for r in recs])
    lines += [f"| **all** | {len(recs):,} | {tot_acc:.3f} | | {np.mean([r['issue'] for r in recs]):.3f} | "
              f"{len(sel):,} |", "", "Selection reasons (a row can have several): "
              + ", ".join(f"{k} {v:,}" for k, v in reasons.most_common()), "",
              "## Top confused (gold → OOF prediction) pairs", ""]
    for s, ps in sorted(confusion_pairs(recs, 5).items()):
        lines.append(f"- {s}: " + "; ".join(f"{g} → {p} ({n})" for (g, p), n in ps))
    lines += ["", "## Manual spot check", "",
              f"50 random Cleanlab-flagged rows with text are in `{a.work}/spot_check.jsonl` (private data folder). "
              "Verdict: see PROJECT_STATE run log."]
    (ROOT / a.report).write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
