"""Loader for LocalLLaMA/typed-decisions parquet files into Decision records."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from mayaz.eval.metrics import Decision


def load_decisions(path: str | Path) -> list[Decision]:
    out: list[Decision] = []
    for row in pq.read_table(path, columns=["id", "gold"]).to_pylist():
        for qid, g in json.loads(row["gold"]).items():
            keys = list(g["probabilities"].keys())
            gold = np.array([g["probabilities"][k] for k in keys], float)
            out.append(Decision(kind=g["type"], keys=keys, pred=np.zeros(len(keys)), gold=gold,
                                gold_label=g["label"], group=f'{row["id"]}/{qid}'))
    return out
