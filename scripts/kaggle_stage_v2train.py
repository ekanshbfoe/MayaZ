"""Stage one V2 generation (17M, Kaggle GPU): code + data datasets and the training kernel.

Usage: python scripts/kaggle_stage_v2train.py --gen g1 --cands research/v2-17m/generations/g1.json [--code] [--data]
Then:  kaggle datasets version -p data/kaggle/v2_code -r zip -m MSG      (with --code; create the first time)
       kaggle datasets create|version -p data/kaggle/v2_17m_data -r zip  (with --data)
       kaggle kernels push -p data/kaggle/v2train_<gen>
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
USER = os.environ.get("MAYAZ_KAGGLE_USER", "aclresearch")  # Kaggle account that owns datasets/kernels
BACKBONE = "jhu-clsp/ettin-encoder-17m"
# R17: Step 0 is only reproducible on a fixed backbone; this commit trained g1-g9 (repo unchanged since 2025-07-16)
BACKBONE_REVISION = "987607455c61e7a5bbc85f7758e0512ea6d0ae4c"
_spec = importlib.util.spec_from_file_location("gate", ROOT / "scripts" / "kaggle_stage_v2gate.py")
gate = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(gate)


def stage_data(only: set[str] | None = None) -> None:
    """only: the train files the candidates use (keeps the upload small); None stages every train*.jsonl."""
    d = ROOT / "data/kaggle/v2_17m_data"
    if d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True)  # flat: Kaggle flattens a single top-level folder anyway
    trains = sorted(p.name for p in (ROOT / "data/mayaz_v2_17m").glob("train*.jsonl"))
    for f in [*(t for t in trains if only is None or t in only), "calib_dev.jsonl"]:
        shutil.copy(ROOT / "data/mayaz_v2_17m" / f, d / f)
        rep = ROOT / "data/mayaz_v2_17m" / f"report_{f.removesuffix('.jsonl')}.json"
        if rep.exists():  # the build report of each staged train file (counts, sha256, licences)
            shutil.copy(rep, d / rep.name)
    shutil.copy(ROOT / "data/mayaz_v2_17m/report.json", d / "v2_17m_report.json")
    (d / "dataset-metadata.json").write_text(json.dumps(
        {"title": "MayaZ v2 17m data", "id": f"{USER}/mayaz-v2-17m-data", "licenses": [{"name": "other"}],
         "isPrivate": True}))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen", required=True)
    ap.add_argument("--cands", required=True)
    ap.add_argument("--code", action="store_true")
    ap.add_argument("--data", action="store_true")
    a = ap.parse_args()
    if a.code:
        gate.build_code(ROOT / "data/kaggle/v2_code")
    if a.data:
        stage_data()
    cands = json.loads((ROOT / a.cands).read_text())
    job = {"backbone": BACKBONE, "cands": cands}
    k = ROOT / f"data/kaggle/v2train_{a.gen}"
    if k.exists():
        shutil.rmtree(k)
    k.mkdir(parents=True)
    runner = (ROOT / "kaggle/v2train/run_v2train.py").read_text()
    (k / "run_v2train.py").write_text(runner.replace("JOB = {}  # replaced by scripts/kaggle_stage_v2train.py",
                                                     f"JOB = {job!r}"))
    (k / "kernel-metadata.json").write_text(json.dumps({
        "id": f"{USER}/mayaz-v2-train-{a.gen}", "title": f"mayaz-v2-train-{a.gen}", "code_file": "run_v2train.py",
        "language": "python", "kernel_type": "script", "is_private": True, "enable_gpu": True,
        "enable_internet": True, "dataset_sources": [f"{USER}/mayaz-v2-code", f"{USER}/mayaz-v2-17m-data"],
        "competition_sources": [], "kernel_sources": [], "model_sources": []}, indent=1))
    print("staged", k, [c["cid"] for c in cands])


if __name__ == "__main__":
    main()
