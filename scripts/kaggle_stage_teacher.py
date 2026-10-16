"""Stage the private Kaggle dataset + kernel for the teacher job.

Usage: python scripts/kaggle_stage_teacher.py pilot|full [n] [dtype] [requests.jsonl] [name] [smoke_n]
(Phase 1: full 0 fp16 data/interim/phase1/teacher_requests.jsonl phase1 20 - kernel mayaz-teacher-phase1, which
labels the first 20 rows as a smoke test and stops on any failure before the rest.)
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
USER = os.environ.get("MAYAZ_KAGGLE_USER", "oceanhave")  # Kaggle account that owns datasets/kernels
DS = "mayaz-teacher-input"


def main(mode: str, n: int = 500, dtype: str = "fp16", requests: str = "data/interim/rows/teacher_requests.jsonl",
         name: str | None = None, smoke: int = 0) -> None:
    ds = ROOT / "data/kaggle/teacher_input"
    if ds.exists():
        shutil.rmtree(ds)
    ds.mkdir(parents=True)
    shutil.copy(ROOT / requests, ds / "teacher_requests.jsonl")
    shutil.copy(ROOT / "src/mayaz/data/teacher.py", ds)
    (ds / "job.json").write_text(json.dumps({"mode": mode, "n": n, "dtype": dtype, "concurrency": 2, "smoke": smoke}))
    (ds / "dataset-metadata.json").write_text(json.dumps(
        {"title": "MayaZ teacher input", "id": f"{USER}/{DS}", "licenses": [{"name": "other"}], "isPrivate": True}))
    k = ROOT / "data/kaggle/teacher_kernel"
    k.mkdir(parents=True, exist_ok=True)
    name = name or mode
    shutil.copy(ROOT / "kaggle/teacher/run_teacher.py", k)
    (k / "kernel-metadata.json").write_text(json.dumps({
        "id": f"{USER}/mayaz-teacher-{name}", "title": f"mayaz-teacher-{name}", "code_file": "run_teacher.py",
        "language": "python", "kernel_type": "script", "is_private": True, "enable_gpu": True,
        "machine_shape": "NvidiaTeslaT4",  # 2x T4; without it a new account gets no GPU (enable_gpu alone is ignored)
        "enable_internet": True, "dataset_sources": [f"{USER}/{DS}"], "competition_sources": [],
        "kernel_sources": [], "model_sources": []}, indent=1))
    print(f"staged {name} ({mode}, {requests}): {ds} and {k}")


if __name__ == "__main__":
    a = sys.argv[1:]
    main(a[0], int(a[1]) if len(a) > 1 else 500, a[2] if len(a) > 2 else "fp16",
         *(a[3:5]), *([int(a[5])] if len(a) > 5 else []))
