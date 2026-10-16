"""Stage the private Kaggle dataset mayaz-v2 for the V2.8 experiment job: v1/ and v2/ folders with the training
files and both calib halves. No test or eval files are included.

Usage: python scripts/stage_v2_data.py [--v1 data/mayaz_v1] [--v2 data/mayaz_v2] [--out data/kaggle/v2_data]
Then:  kaggle datasets create|version -p data/kaggle/v2_data -r zip
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FILES = ("train.jsonl", "train_gen.jsonl", "calib_dev.jsonl", "calib_holdout.jsonl")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--v1", default="data/mayaz_v1")
    ap.add_argument("--v2", default="data/mayaz_v2")
    ap.add_argument("--out", default="data/kaggle/v2_data")
    a = ap.parse_args()
    out = ROOT / a.out
    if out.exists():
        shutil.rmtree(out)
    for tag, src in (("v1", ROOT / a.v1), ("v2", ROOT / a.v2)):
        (out / tag).mkdir(parents=True)
        for f in FILES:
            if (src / f).exists() and not (tag == "v1" and f == "train_gen.jsonl"):
                shutil.copyfile(src / f, out / tag / f)
    (out / "dataset-metadata.json").write_text(json.dumps(
        {"title": "mayaz-v2", "id": f"{os.environ.get('MAYAZ_KAGGLE_USER', 'aclresearch')}/mayaz-v2",
         "licenses": [{"name": "other"}], "isPrivate": True}))
    print(sorted(str(p.relative_to(out)) for p in out.rglob("*.jsonl")))


if __name__ == "__main__":
    main()
