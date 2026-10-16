"""Family step 3: build the distillation data for job K2 from the K1 teacher logits.

Usage: python scripts/build_distil.py --teacher-dir runs/teacher/teacher [--alpha 0.5] [--tau 2.0]
           [--v1 data/mayaz_v1] [--out data/kaggle/kd_data]
Writes OUT/{v1,kd_in,kd_cf}/{train,calib_dev,calib_holdout}.jsonl (+ dataset-metadata.json for the private Kaggle
dataset mayaz-kd). Only train.jsonl differs between folders; the calib halves are copied byte-identical, and test /
eval data are never read or written. OUT/kd_report.json: coverage, mean gold target before / after, how often the
teacher's argmax disagrees with gold.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path

import numpy as np

from mayaz.train.data import load_items
from mayaz.train.distil import distil_items

ROOT = Path(__file__).resolve().parents[1]
USER = os.environ.get("MAYAZ_KAGGLE_USER", "aclresearch")  # Kaggle account that owns datasets/kernels


def read_logits(path: Path) -> dict[str, dict]:
    return {(r := json.loads(line))["id"]: r for line in open(path)}


def stats(items: list[dict], logits: dict[str, dict]) -> dict:
    gold = np.mean([it["target"][it["gold"]] for it in items])
    dis = [z["keys"][int(np.argmax(z["logits"]))] != it["gold"] for it in items if (z := logits.get(it["id"]))]
    return {"mean_gold_target": round(float(gold), 4),
            "teacher_argmax_not_gold": round(float(np.mean(dis)), 4) if dis else None}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher-dir", required=True)
    ap.add_argument("--alpha", type=float, default=0.5)
    ap.add_argument("--tau", type=float, default=2.0)
    ap.add_argument("--v1", default="data/mayaz_v1")
    ap.add_argument("--out", default="data/kaggle/kd_data")
    a = ap.parse_args()
    v1, out, tdir = ROOT / a.v1, ROOT / a.out, Path(a.teacher_dir)
    if out.exists():
        shutil.rmtree(out)
    train = load_items(v1 / "train.jsonl")
    report = {"alpha": a.alpha, "tau": a.tau, "train": len(train), "v1": stats(train, {})}
    folders = {"v1": None, "kd_in": "teacher_logits_in.jsonl", "kd_cf": "teacher_logits_cf.jsonl"}
    for name, src in folders.items():
        d = out / name
        d.mkdir(parents=True)
        for split in ("calib_dev", "calib_holdout"):
            shutil.copy(v1 / f"{split}.jsonl", d / f"{split}.jsonl")
        if src is None:
            shutil.copy(v1 / "train.jsonl", d / "train.jsonl")
            continue
        logits = read_logits(tdir / src)
        items, st = distil_items(train, logits, a.alpha, a.tau)
        if st["missing_teacher"]:
            raise SystemExit(f"{src}: {st['missing_teacher']} training items have no teacher logits")
        with open(d / "train.jsonl", "w") as f:
            for it in items:
                f.write(json.dumps(it, ensure_ascii=False) + "\n")
        report[name] = {**st, **stats(items, logits)}
    (out / "dataset-metadata.json").write_text(json.dumps(
        {"title": "MayaZ KD data", "id": f"{USER}/mayaz-kd", "licenses": [{"name": "other"}], "isPrivate": True}))
    (out / "kd_report.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
