"""Score reference baselines (Uniform, train-label Prior) on the typed-decisions test split with our harness."""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from mayaz.eval.metrics import summarize
from mayaz.eval.typed_decisions import load_decisions

RAW = Path(__file__).resolve().parents[1] / "data/raw/typed_decisions"


def main() -> None:
    train, test = load_decisions(RAW / "train.parquet"), load_decisions(RAW / "test.parquet")

    def qkey(d):
        case, qid = d.group.split("/")
        return case.removeprefix("tr_").rsplit("_", 1)[0], qid

    prior = defaultdict(lambda: None)
    for d in train:
        k = qkey(d)
        prior[k] = d.gold if prior[k] is None else prior[k] + d.gold
    out = {}
    for x in test:
        x.pred = np.full(len(x.keys), 1 / len(x.keys))
    out["uniform"] = summarize(test)["overall"]
    for x in test:
        p = prior[qkey(x)]
        x.pred = p / p.sum()
    out["prior_mean_train_gold"] = summarize(test)["overall"]
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
