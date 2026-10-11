"""V2.8: pick the v2 winner on calib-dev, then compare it with v1 once on calib-holdout.

Usage: python scripts/select_v2.py --preds RUN/preds [--baseline v1_baseline] [--out doc/runs/v2_selection.json]
Eligible: calib-dev micro accuracy above v1's, and no non-subjective source down by more than
max(1.0 pt, Wilson half-width of that source). Winner = the eligible candidate with the best calib-dev accuracy.
Only the winner's (and v1's) calib-holdout predictions are read. Stop rule: winner - v1 < +2 pt on calib-holdout.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from mayaz.model.render import TextEncoder
from mayaz.train.data import load_items, make_examples
from mayaz.train.evaluate import evaluate, wilson

SUBJECTIVE = {"amazon_reviews", "go_emotions"}
STOP_GAIN = 0.02


def score(items_path: str, pred_path: Path) -> dict:
    ex = make_examples(load_items(items_path), TextEncoder())
    preds = {}
    for line in open(pred_path):
        r = json.loads(line)
        preds[r["id"]] = np.asarray(r["pred"])
    return evaluate(ex, [preds[e.item["id"]] for e in ex])


def eligible(cand: dict, base: dict) -> tuple[bool, list[str]]:
    why = []
    if cand["overall"]["accuracy"] <= base["overall"]["accuracy"]:
        why.append("not above v1 overall")
    for s, b in base["by_source"].items():
        if s in SUBJECTIVE:
            continue
        lo, hi = wilson(b["accuracy"] * b["n"], b["n"])
        tol = max(0.01, (hi - lo) / 2)
        drop = b["accuracy"] - cand["by_source"][s]["accuracy"]
        if drop > tol:
            why.append(f"{s} -{drop:.3f} > {tol:.3f}")
    return not why, why


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--preds", required=True)
    ap.add_argument("--data", default="data/mayaz_v1")
    ap.add_argument("--baseline", default="v1_baseline")
    ap.add_argument("--out", default="doc/runs/v2_selection.json")
    a = ap.parse_args()
    root = Path(a.preds)
    dev = f"{a.data}/calib_dev.jsonl"
    base = score(dev, root / a.baseline / "calib_dev.jsonl")
    table = {}
    for d in sorted(p for p in root.iterdir() if p.is_dir() and p.name != a.baseline):
        r = score(dev, d / "calib_dev.jsonl")
        ok, why = eligible(r, base)
        table[d.name] = {"dev_acc": r["overall"]["accuracy"], "dev_soft_ce": r["overall"]["soft_ce"],
                         "dev_macro": r["macro_source_acc"], "eligible": ok, "why_not": why,
                         "by_source": {s: round(b["accuracy"], 4) for s, b in r["by_source"].items()}}
        print(f"{d.name:14s} dev_acc={r['overall']['accuracy']:.4f} eligible={ok} {why}", flush=True)
    ok = {k: v for k, v in table.items() if v["eligible"]}
    res = {"v1_dev_acc": base["overall"]["accuracy"], "candidates": table}
    if ok:
        win = max(ok, key=lambda k: ok[k]["dev_acc"])
        hold = f"{a.data}/calib_holdout.jsonl"
        w, v1 = score(hold, root / win / "calib_holdout.jsonl"), score(hold, root / a.baseline / "calib_holdout.jsonl")
        gain = w["overall"]["accuracy"] - v1["overall"]["accuracy"]
        res.update({"winner": win, "holdout": {
            "winner": {k: w["overall"][k] for k in ("accuracy", "acc_lo", "acc_hi", "soft_ce", "brier", "ece")},
            "v1": {k: v1["overall"][k] for k in ("accuracy", "acc_lo", "acc_hi", "soft_ce", "brier", "ece")},
            "gain": gain, "stop_rule_triggered": gain < STOP_GAIN,
            "by_source": {s: {"v1": round(v1["by_source"][s]["accuracy"], 4),
                              "winner": round(w["by_source"][s]["accuracy"], 4)} for s in v1["by_source"]}}})
        print(f"winner {win}: holdout {w['overall']['accuracy']:.4f} vs v1 {v1['overall']['accuracy']:.4f} "
              f"(gain {gain:+.4f}; stop rule {'TRIGGERED' if gain < STOP_GAIN else 'not triggered'})")
    else:
        res["winner"] = None
        print("no eligible candidate: v1 stays")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
