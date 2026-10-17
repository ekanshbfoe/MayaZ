"""Stage the Phase 1b dual-teacher Kaggle job (rev. 3 roadmap): private dataset + kernel on 2x T4.

Usage: python scripts/kaggle_stage_dualteacher.py smoke|full [--folds data/interim/dualteacher]
Run scripts/build_dualteacher_folds.py first. Then:
       kaggle datasets create|version -p data/kaggle/dualteacher_input -r zip -m MSG
       kaggle kernels push -p data/kaggle/dualteacher_kernel --accelerator NvidiaTeslaT4
smoke: fold 0 only, a 12,000-row pool, 1 epoch (about 450 updates: long enough to see DeBERTa leave its plateau), 20
Qwen items per set - both GPUs at once, to
measure rows/s, VRAM and prefix caching before the full run. full: the fidelity contract of the approved plan
(30k pool per fold, 2 epochs, max_len 256, 10% cal split, effective batch 32, seed 1000 + fold) - never changed
for speed.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path

from mayaz.data.sources import TEACHERS

ROOT = Path(__file__).resolve().parents[1]
USER = os.environ.get("MAYAZ_KAGGLE_USER", "oceanhave")  # Kaggle account that owns datasets/kernels
DS = "mayaz-dualteacher-input"
CODE = ["kaggle/dualteacher/dt_lib.py", "kaggle/dualteacher/prep_deberta.py", "kaggle/dualteacher/deberta_crossfit.py",
        "kaggle/dualteacher/qwen_score.py", "src/mayaz/teachers/rows.py", "src/mayaz/teachers/prompts.py",
        "src/mayaz/teachers/calibrate.py"]
FULL_POOL = {"paws": 8000, "wanli": 8000, "boolq": 6000, "mnli": 8000}  # top-up order: MNLI last


def job_for(mode: str) -> dict:
    smoke = mode == "smoke"
    return {
        "mode": mode, "smoke": smoke, "smoke_frac": 1.0, "folds": [0] if smoke else [0, 1, 2, 3, 4], "run_qwen": True,
        "pool": {k: 3000 for k in FULL_POOL} if smoke else FULL_POOL, "max_len": 256,
        "train": {"epochs": 1 if smoke else 2, "phys_batch": 8, "eff_batch": 32, "lr": 6e-6, "llrd": 0.9,
                  "head_lr": 5e-5, "warmup": 0.1},
        "deberta": TEACHERS["deberta"], "deberta_dir": "/tmp/deberta",
        "qwen_model": TEACHERS["qwen"], "qwen_dir": "/tmp/qwen",
        "qwen": {"python": "3.11", "vllm": "0.6.6.post1", "extra": ["transformers==4.47.1", "setuptools"],
                 "max_model_len": 4096, "max_model_len_cap": 8192, "gpu_mem": 0.92, "max_num_seqs": 64, "smoke_n": 20},
    }


def stage(mode: str, folds: Path, out: Path = ROOT / "data/kaggle") -> tuple[Path, Path]:
    ds = out / "dualteacher_input"
    if ds.exists():
        shutil.rmtree(ds)
    (ds / "code").mkdir(parents=True)
    for f in ("items.jsonl", "agree_paws.jsonl", "agree_boolq.jsonl", "exclusion_keys.txt", "manifest.json"):
        shutil.copy(folds / f, ds / f)
    for f in CODE:
        shutil.copy(ROOT / f, ds / "code")
    (ds / "job.json").write_text(json.dumps(job_for(mode), indent=1))
    (ds / "dataset-metadata.json").write_text(json.dumps(
        {"title": "MayaZ dual-teacher input", "id": f"{USER}/{DS}", "licenses": [{"name": "other"}],
         "isPrivate": True}))
    k = out / "dualteacher_kernel"
    if k.exists():
        shutil.rmtree(k)
    k.mkdir(parents=True)
    shutil.copy(ROOT / "kaggle/dualteacher/run_dualteacher.py", k)
    (k / "kernel-metadata.json").write_text(json.dumps({
        "id": f"{USER}/mayaz-dualteacher-{mode}", "title": f"mayaz-dualteacher-{mode}",
        "code_file": "run_dualteacher.py", "language": "python", "kernel_type": "script", "is_private": True,
        "enable_gpu": True, "machine_shape": "NvidiaTeslaT4", "enable_internet": True,
        "dataset_sources": [f"{USER}/{DS}"], "competition_sources": [], "kernel_sources": [], "model_sources": []},
        indent=1))
    return ds, k


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["smoke", "full"])
    ap.add_argument("--folds", default="data/interim/dualteacher")
    a = ap.parse_args()
    ds, k = stage(a.mode, ROOT / a.folds)
    print(f"staged {a.mode}: {ds} and {k}")


if __name__ == "__main__":
    main()
