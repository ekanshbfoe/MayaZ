"""Stage the Gen 4 teacher kernels (g32-4 amendment): one private input dataset and one 2x T4 kernel per teacher.

Usage: python scripts/kaggle_stage_teacher32.py --set fold|fold2|block [--limit N]
       kaggle datasets create|version -p data/kaggle/teacher32_input -r zip -m MSG
       kaggle kernels push -p data/kaggle/teacher32_<teacher>_<set>
The dataset holds the pilot fold and the block (data/mayaz_v2_32m/intent_soft) and the code (kaggle/teacher32/score.py,
src/mayaz/teachers/letters.py); every kernel refuses an item that is not in them (the set is chosen by name).
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
USER = os.environ.get("MAYAZ_KAGGLE_USER", "oceanhave")
DS = "mayaz-teacher32-intent"
TEACHERS = {"qwen": {"repo": "Qwen/Qwen2.5-32B-Instruct-AWQ", "revision": "5c7cb76a268fc6cfbb9c4777eb24ba6e27f9ee6c"},
            "mistral": {"repo": "stelterlab/Mistral-Small-24B-Instruct-2501-AWQ",
                        "revision": "cbda099649a0188dd888d44f0e4964d8d982dc9a"}}
VENV = {"python": "3.11", "vllm": "0.6.6.post1", "extra": ["transformers==4.47.1", "setuptools"]}  # Phase 1b stack


def stage_dataset(src: Path = ROOT / "data/mayaz_v2_32m/intent_soft") -> Path:
    ds = ROOT / "data/kaggle/teacher32_input"
    if ds.exists():
        shutil.rmtree(ds)
    (ds / "code").mkdir(parents=True)
    for f in ("block.jsonl", "fold.jsonl", "fold2.jsonl", "report.json"):
        os.link(src / f, ds / f)
    shutil.copy2(ROOT / "kaggle/teacher32/score.py", ds / "code/score.py")
    shutil.copy2(ROOT / "src/mayaz/teachers/letters.py", ds / "code/letters.py")
    (ds / "teacher32_marker.json").write_text(json.dumps(json.loads((src / "report.json").read_text()), indent=1))
    (ds / "dataset-metadata.json").write_text(json.dumps({"title": "MayaZ teacher32 intent", "id": f"{USER}/{DS}",
                                                          "licenses": [{"name": "other"}], "isPrivate": True}))
    return ds


def stage_kernel(teacher: str, item_set: str, limit: int) -> Path:
    name = f"{teacher}_{item_set}"
    job = {"name": name, "teacher": teacher, "model": TEACHERS[teacher], "venv": VENV, "items": f"{item_set}.jsonl",
           "max_len": 2048, "limit": limit}
    k = ROOT / f"data/kaggle/teacher32_{name}"
    if k.exists():
        shutil.rmtree(k)
    k.mkdir(parents=True)
    runner = (ROOT / "kaggle/teacher32/run.py").read_text()
    marker = "JOB = {}  # replaced by scripts/kaggle_stage_teacher32.py"
    assert marker in runner
    (k / "run.py").write_text(runner.replace(marker, f"JOB = {job!r}"))
    slug = f"mayaz-teacher32-{teacher}-{item_set}"
    (k / "kernel-metadata.json").write_text(json.dumps({
        "id": f"{USER}/{slug}", "title": slug, "code_file": "run.py", "language": "python", "kernel_type": "script",
        "is_private": True, "enable_gpu": True, "enable_internet": True, "dataset_sources": [f"{USER}/{DS}"],
        "competition_sources": [], "kernel_sources": [], "model_sources": []}, indent=1))
    return k


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", choices=("fold", "fold2", "block"), required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--teachers", default="qwen,mistral")
    a = ap.parse_args()
    print("dataset", stage_dataset())
    for t in a.teachers.split(","):
        print("kernel", stage_kernel(t, a.set, a.limit))


if __name__ == "__main__":
    main()
