"""Stage the private code dataset + kernel for a Kaggle training job.

Usage: python scripts/kaggle_stage_train.py smoke|full|oof|heldout
Then:  kaggle datasets create|version -p data/kaggle/train_code -r zip
       kaggle kernels push -p data/kaggle/train_kernel
smoke = 200 optimizer steps, validation at the end only (≤ 15 min); full = 3 epochs, validation every 20k samples;
oof = 5-fold out-of-fold students on mayaz-v2-work (scripts/build_oof_probe.py), ~1 GPU-h;
heldout = M3.6, the frozen v1 checkpoint on test + eval sets (user-approved), ~15 min.
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
USER = "oceanhave"
CODE_DS = "mayaz-code"
JOBS = {"smoke": {"epochs": 1, "max_steps": 200, "eval_every": 10**9},
        "full": {"epochs": 3, "eval_every": 20_000},
        "oof": {"script": "train_oof", "epochs": 3, "folds": 5},
        "heldout": {"script": "evaluate_heldout"}}
DATA_DS = {"smoke": "mayaz-v1", "full": "mayaz-v1", "oof": "mayaz-v2-work", "heldout": "mayaz-v1"}
EXTRA_DS = {"heldout": ["mayaz-v1-baseline"]}


def main(mode: str) -> None:
    ds = ROOT / "data/kaggle/train_code"
    if ds.exists():
        shutil.rmtree(ds)
    ignore = shutil.ignore_patterns("__pycache__", "*.pyc", ".pytest_cache")
    for d in ("src", "tests"):
        shutil.copytree(ROOT / d, ds / d, ignore=ignore)
    (ds / "scripts").mkdir()
    for script in ("train.py", "train_oof.py", "evaluate_heldout.py"):
        shutil.copy(ROOT / "scripts" / script, ds / "scripts")
    shutil.copy(ROOT / "pyproject.toml", ds)
    (ds / "job.json").write_text(json.dumps({"mode": mode, **JOBS[mode]}))
    (ds / "dataset-metadata.json").write_text(json.dumps(
        {"title": "MayaZ code", "id": f"{USER}/{CODE_DS}", "licenses": [{"name": "other"}], "isPrivate": True}))
    k = ROOT / "data/kaggle/train_kernel"
    k.mkdir(parents=True, exist_ok=True)
    shutil.copy(ROOT / "kaggle/train/run_train.py", k)
    (k / "kernel-metadata.json").write_text(json.dumps({
        "id": f"{USER}/mayaz-train-{mode}", "title": f"mayaz-train-{mode}", "code_file": "run_train.py",
        "language": "python", "kernel_type": "script", "is_private": True, "enable_gpu": True,
        "enable_internet": True, "dataset_sources": [f"{USER}/{CODE_DS}", f"{USER}/{DATA_DS[mode]}",
                                               *(f"{USER}/{d}" for d in EXTRA_DS.get(mode, []))],
        "competition_sources": [], "kernel_sources": [], "model_sources": []}, indent=1))
    print(f"staged {mode}: {ds} and {k}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "smoke")
