"""Stage the private Kaggle dataset + kernel for the teacher job.

Usage: python scripts/kaggle_stage_teacher.py pilot|full [n] [dtype]
Then:  kaggle datasets create (or version) -p data/kaggle/teacher_input
       kaggle kernels push -p data/kaggle/teacher_kernel
"""
from __future__ import annotations

import json
import os
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
USER = os.environ.get("MAYAZ_KAGGLE_USER", "aclresearch")  # Kaggle account that owns datasets/kernels
DS = "mayaz-teacher-input"


def main(mode: str, n: int = 500, dtype: str = "fp16") -> None:
    ds = ROOT / "data/kaggle/teacher_input"
    ds.mkdir(parents=True, exist_ok=True)
    shutil.copy(ROOT / "data/interim/rows/teacher_requests.jsonl", ds)
    shutil.copy(ROOT / "src/mayaz/data/teacher.py", ds)
    (ds / "job.json").write_text(json.dumps({"mode": mode, "n": n, "dtype": dtype, "concurrency": 2}))
    (ds / "dataset-metadata.json").write_text(json.dumps(
        {"title": "MayaZ teacher input", "id": f"{USER}/{DS}", "licenses": [{"name": "other"}]}))
    k = ROOT / "data/kaggle/teacher_kernel"
    k.mkdir(parents=True, exist_ok=True)
    shutil.copy(ROOT / "kaggle/teacher/run_teacher.py", k)
    (k / "kernel-metadata.json").write_text(json.dumps({
        "id": f"{USER}/mayaz-teacher-{mode}", "title": f"mayaz-teacher-{mode}", "code_file": "run_teacher.py",
        "language": "python", "kernel_type": "script", "is_private": True, "enable_gpu": True,
        "enable_internet": True, "dataset_sources": [f"{USER}/{DS}"], "competition_sources": [],
        "kernel_sources": [], "model_sources": []}, indent=1))
    print(f"staged {mode}: {ds} and {k}")


if __name__ == "__main__":
    a = sys.argv[1:]
    main(a[0], int(a[1]) if len(a) > 1 else 500, a[2] if len(a) > 2 else "fp16")
