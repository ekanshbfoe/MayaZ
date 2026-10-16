"""Stage the private code dataset + kernel for a Kaggle training job.

Usage: python scripts/kaggle_stage_train.py smoke|full|oof|heldout|exp|teacher|students [--ckpt-dataset NAME]
Then:  kaggle datasets create|version -p data/kaggle/train_code -r zip
       kaggle kernels push -p data/kaggle/train_kernel
smoke = 200 optimizer steps, validation at the end only (≤ 15 min); full = 3 epochs, validation every 20k samples;
oof = 5-fold out-of-fold students on mayaz-v2-work (scripts/build_oof_probe.py), ~1 GPU-h;
heldout = M3.6, the frozen v1 checkpoint on test + eval sets (user-approved), ~15 min; --ckpt-dataset evaluates the
checkpoint of another private dataset instead (family K3: mayaz-68m-f68v1), as kernel mayaz-train-heldout-<NAME>;
exp = V2.8 runs E0/E3/E5/E7 + 68m fallback (F68) + greedy soup + calib predictions on mayaz-v2
(scripts/stage_v2_data.py), ~2.5 h;
teacher = family K1, scripts/teacher_logits.py: the frozen 68M (mayaz-68m-f68v1) on v1 train (in-sample) plus two
cross-fit 68m halves, ~0.7 h;
students = family K2, distilled 32m / 17m runs on mayaz-kd (scripts/build_distil.py) via run_experiments, ~1.6 h.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
USER = os.environ.get("MAYAZ_KAGGLE_USER", "aclresearch")  # Kaggle account that owns datasets/kernels
CODE_DS = "mayaz-code"
JOBS = {"smoke": {"epochs": 1, "max_steps": 200, "eval_every": 10**9},
        "full": {"epochs": 3, "eval_every": 20_000},
        "oof": {"script": "train_oof", "epochs": 3, "folds": 5},
        "heldout": {"script": "evaluate_heldout"},
        "exp": {"script": "run_experiments", "runs": [
            {"name": "E0_s1", "data": "v1", "seed": 1}, {"name": "E0_s2", "data": "v1", "seed": 2},
            {"name": "E3_s0", "data": "v2", "seed": 0}, {"name": "E3_s1", "data": "v2", "seed": 1},
            {"name": "E3_s2", "data": "v2", "seed": 2},
            {"name": "E5_s0", "data": "v2", "seed": 0, "extra": ["train_gen.jsonl"]},
            {"name": "E5_s1", "data": "v2", "seed": 1, "extra": ["train_gen.jsonl"]},
            {"name": "E7_s0", "data": "v2", "seed": 0, "epochs": 5},
            {"name": "F68_v1", "data": "v1", "seed": 0, "backbone": "jhu-clsp/ettin-encoder-68m"},
            {"name": "F68_v2", "data": "v2", "seed": 0, "backbone": "jhu-clsp/ettin-encoder-68m"}]},
        "teacher": {"script": "teacher_logits", "backbone": "jhu-clsp/ettin-encoder-68m",
                    "ckpt_dataset": "mayaz-68m-f68v1"},
        "students": {"script": "run_experiments", "runs": [
            {"name": "S32_in", "data": "kd_in", "seed": 0},
            {"name": "S32_cf", "data": "kd_cf", "seed": 0},
            {"name": "S32_cf5", "data": "kd_cf", "seed": 0, "epochs": 5},
            {"name": "S17_v1", "data": "v1", "seed": 0, "backbone": "jhu-clsp/ettin-encoder-17m", "lr_encoder": 1e-4},
            {"name": "S17_cf", "data": "kd_cf", "seed": 0, "backbone": "jhu-clsp/ettin-encoder-17m",
             "lr_encoder": 1e-4},
            {"name": "S17_cf5", "data": "kd_cf", "seed": 0, "epochs": 5, "backbone": "jhu-clsp/ettin-encoder-17m",
             "lr_encoder": 1e-4}]}}
DATA_DS = {"smoke": "mayaz-v1", "full": "mayaz-v1", "oof": "mayaz-v2-work", "heldout": "mayaz-v1", "exp": "mayaz-v2",
           "teacher": "mayaz-v2", "students": "mayaz-kd"}
EXTRA_DS = {"heldout": ["mayaz-v1-baseline"], "exp": ["mayaz-v1-baseline"], "teacher": ["mayaz-68m-f68v1"],
            "students": ["mayaz-v1-baseline"]}


def main(mode: str, ckpt_dataset: str | None = None) -> None:
    ds = ROOT / "data/kaggle/train_code"
    if ds.exists():
        shutil.rmtree(ds)
    ignore = shutil.ignore_patterns("__pycache__", "*.pyc", ".pytest_cache")
    for d in ("src", "tests"):
        shutil.copytree(ROOT / d, ds / d, ignore=ignore)
    (ds / "scripts").mkdir()
    for script in ("train.py", "train_oof.py", "evaluate_heldout.py", "run_experiments.py", "soup.py",
                   "teacher_logits.py"):
        shutil.copy(ROOT / "scripts" / script, ds / "scripts")
    shutil.copy(ROOT / "pyproject.toml", ds)
    job = {"mode": mode, **JOBS[mode]}
    extra = EXTRA_DS.get(mode, [])
    slug = f"mayaz-train-{mode}"
    if ckpt_dataset:
        job["ckpt_dataset"] = ckpt_dataset
        extra = [ckpt_dataset]
        slug = f"{slug}-{ckpt_dataset.removeprefix('mayaz-')}"
    (ds / "job.json").write_text(json.dumps(job))
    (ds / "dataset-metadata.json").write_text(json.dumps(
        {"title": "MayaZ code", "id": f"{USER}/{CODE_DS}", "licenses": [{"name": "other"}], "isPrivate": True}))
    k = ROOT / "data/kaggle/train_kernel"
    k.mkdir(parents=True, exist_ok=True)
    shutil.copy(ROOT / "kaggle/train/run_train.py", k)
    (k / "kernel-metadata.json").write_text(json.dumps({
        "id": f"{USER}/{slug}", "title": slug, "code_file": "run_train.py",
        "language": "python", "kernel_type": "script", "is_private": True, "enable_gpu": True,
        "enable_internet": True, "dataset_sources": [f"{USER}/{CODE_DS}", f"{USER}/{DATA_DS[mode]}",
                                               *(f"{USER}/{d}" for d in extra)],
        "competition_sources": [], "kernel_sources": [], "model_sources": []}, indent=1))
    print(f"staged {mode}: {ds} and {k}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", nargs="?", default="smoke", choices=list(JOBS))
    ap.add_argument("--ckpt-dataset", default=None, help="heldout: private dataset holding the checkpoint to evaluate")
    a = ap.parse_args()
    main(a.mode, a.ckpt_dataset)
