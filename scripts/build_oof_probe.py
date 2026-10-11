"""Build the V2.2 out-of-fold work folder: full-option probe rows for every training row (except typed_decisions,
whose gold is already soft), plus the calib halves.

Usage: python scripts/build_oof_probe.py --data data/mayaz_v1 --out data/mayaz_v2_work
Inputs: <data>/train.jsonl (which rows are train), data/interim/rows/train/*.jsonl (full option sets) and the
Kev-4B teacher distributions (distractor choice for sets above 64 options).
"""
from __future__ import annotations

import argparse
import json
import shutil
from collections import Counter
from pathlib import Path

from mayaz.clean.oof import probe_item
from mayaz.data.schema import validate_item
from mayaz.data.sources import Row

ROOT = Path(__file__).resolve().parents[1]
SKIP = {"typed_decisions"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/mayaz_v1")
    ap.add_argument("--rows", default="data/interim/rows/train")
    ap.add_argument("--teacher", default="data/interim/teacher/full/teacher_full.jsonl")
    ap.add_argument("--out", default="data/mayaz_v2_work")
    a = ap.parse_args()
    data, out = ROOT / a.data, ROOT / a.out
    out.mkdir(parents=True, exist_ok=True)
    train_rows = {json.loads(line)["meta"]["row_id"] for line in open(data / "train.jsonl")}
    teacher = {}
    for line in open(ROOT / a.teacher):
        r = json.loads(line)
        teacher[r["row_id"]] = r["probs"]
    probes, n = [], Counter()
    for p in sorted((ROOT / a.rows).glob("*.jsonl")):
        if p.stem in SKIP:
            continue
        for line in p.open():
            r = Row(**json.loads(line))
            if r.row_id not in train_rows:
                continue
            it = probe_item(r, teacher.get(r.row_id))
            errs = validate_item(it)
            if errs:
                raise ValueError(f"{r.row_id}: {errs}")
            probes.append(it)
            n[r.source] += 1
    with open(out / "oof_probe.jsonl", "w") as f:
        for it in probes:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    for name in ("train", "calib_dev"):
        shutil.copy(data / f"{name}.jsonl", out / f"{name}.jsonl")
    print(len(probes), dict(sorted(n.items())))


if __name__ == "__main__":
    main()
