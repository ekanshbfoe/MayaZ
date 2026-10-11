"""Score a saved predictions file (val_predictions.jsonl: {id, keys, pred}) against an items file.

Usage: python scripts/score_predictions.py --items data/mayaz_v1/calib_holdout.jsonl --pred RUN/val_predictions.jsonl
Only the items in --items are scored; every one of them must have a prediction.
"""
from __future__ import annotations

import argparse
import json

import numpy as np

from mayaz.model.render import TextEncoder
from mayaz.train.data import load_items, make_examples
from mayaz.train.evaluate import evaluate


def score(items_path: str, pred_path: str) -> dict:
    items = load_items(items_path)
    preds = {}
    for line in open(pred_path):
        r = json.loads(line)
        preds[r["id"]] = r
    ex = make_examples(items, TextEncoder())
    probs = []
    for e in ex:
        r = preds[e.item["id"]]
        if r["keys"] != e.keys:
            raise ValueError(f"{e.item['id']}: option order differs from the items file")
        probs.append(np.asarray(r["pred"], dtype=np.float64))
    return evaluate(ex, probs)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", required=True)
    ap.add_argument("--pred", required=True)
    ap.add_argument("--out")
    a = ap.parse_args()
    res = score(a.items, a.pred)
    if a.out:
        with open(a.out, "w") as f:
            json.dump(res, f, indent=1)
    o = res["overall"]
    print(" ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" for k, v in o.items()))
    for s, b in res["by_source"].items():
        print(f"  {s:18s} n={b['n']:4d} acc={b['accuracy']:.3f}")


if __name__ == "__main__":
    main()
