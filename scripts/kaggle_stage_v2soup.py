"""Stage the g20-nodrop greedy soup (engineer request 2026-10-29) as the private CPU kernel mayaz-v2soup-g20
running kaggle/v2soup/run_v2soup.py. Evaluation only: weight averaging, export, calib-holdout scoring.

Usage: python scripts/kaggle_stage_v2soup.py
Rebuilds the private code dataset as kaggle_stage_v2laya.py does (best/ kept). Then:
       kaggle datasets version -p data/kaggle/v2_code -r zip -m MSG
       kaggle kernels push -p data/kaggle/v2soup_g20
"""
from __future__ import annotations

import importlib.util
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main() -> None:
    gate, gen = _load("kaggle_stage_v2gate"), _load("kaggle_stage_v2gen")
    code = ROOT / "data/kaggle/v2_code"
    gate.build_code(code)
    gen.stage_best(code, json.loads((ROOT / "research/v2-17m/best.json").read_text()),
                   ROOT / "research/v2-17m/noise_floor.json")
    k = ROOT / "data/kaggle/v2soup_g20"
    if k.exists():
        shutil.rmtree(k)
    k.mkdir(parents=True)
    shutil.copy(ROOT / "kaggle/v2soup/run_v2soup.py", k / "run_v2soup.py")
    u = gate.USER
    (k / "kernel-metadata.json").write_text(json.dumps({
        "id": f"{u}/mayaz-v2soup-g20", "title": "mayaz-v2soup-g20", "code_file": "run_v2soup.py",
        "language": "python", "kernel_type": "script", "is_private": True, "enable_gpu": False,
        "enable_internet": True,
        "dataset_sources": [f"{u}/{gate.CODE_DS}", f"{u}/mayaz-v2-17m-data", f"{u}/mayaz-v2-cpu-input"],
        "competition_sources": [],
        "kernel_sources": [f"{u}/mayaz-v2-gen-g20", f"{u}/mayaz-v2laya-mayaz-s5", f"{u}/mayaz-v2laya-mayaz-s4"],
        "model_sources": []}, indent=1))
    print("staged", k.name)


if __name__ == "__main__":
    main()
