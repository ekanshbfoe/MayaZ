"""Stage the V2 diagnostic suite on Kaggle (CPU-only kernels; no GPU quota).

Usage: python scripts/kaggle_stage_v2diag.py
Then:  kaggle datasets create|version -p data/kaggle/v2diag_code -r zip
       kaggle kernels push -p data/kaggle/v2diag_k0            (wait for COMPLETE)
       kaggle kernels push -p data/kaggle/v2diag_e{1,2,3}      (in parallel)
       kaggle kernels push -p data/kaggle/v2diag_k5            (after E1-E3)
smoke = 1 item per tier (preflight + forward pass) before E1-E3.
E1 = 17M + 32M (all items), E2 / E3 = 68M shards 0 / 1. Each E kernel runs 4 single-threaded worker processes.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
USER = "oceanhave"
PIP = ["onnxruntime==1.23.2", "tokenizers==0.23.3"]
K0 = f"{USER}/mayaz-v2diag-k0"
STAGES = {
    "k0": {"stage": "ingest", "sources": ["mayaz-v2diag-code", "mayaz-v1"], "kernels": []},
    "e1": {"stage": "eval", "tiers": ["mayaz-17m", "mayaz-32m"], "shard": 0, "n_shards": 1, "workers": 4,
           "sources": ["mayaz-v2diag-code", "mayaz-jevbench-input"], "kernels": [K0]},
    "e2": {"stage": "eval", "tiers": ["mayaz-68m"], "shard": 0, "n_shards": 2, "workers": 4,
           "sources": ["mayaz-v2diag-code", "mayaz-jevbench-input"], "kernels": [K0]},
    "e3": {"stage": "eval", "tiers": ["mayaz-68m"], "shard": 1, "n_shards": 2, "workers": 4,
           "sources": ["mayaz-v2diag-code", "mayaz-jevbench-input"], "kernels": [K0]},
    "smoke": {"stage": "eval", "tiers": ["mayaz-17m", "mayaz-32m", "mayaz-68m"], "shard": 0, "n_shards": 1,
              "workers": 1, "limit": 1, "sources": ["mayaz-v2diag-code", "mayaz-jevbench-input"], "kernels": [K0]},
    "k5": {"stage": "aggregate", "sources": ["mayaz-v2diag-code"],
           "kernels": [K0, *(f"{USER}/mayaz-v2diag-{e}" for e in ("e1", "e2", "e3"))]},
}


def main() -> None:
    ds = ROOT / "data/kaggle/v2diag_code"
    if ds.exists():
        shutil.rmtree(ds)
    ignore = shutil.ignore_patterns("__pycache__", "*.pyc")
    shutil.copytree(ROOT / "src/mayaz", ds / "code/src/mayaz", ignore=ignore)
    shutil.copytree(ROOT / "server/app", ds / "code/server/app", ignore=ignore)
    (ds / "code/scripts").mkdir(parents=True)
    for s in ("v2diag_ingest.py", "v2diag_evaluate.py", "v2diag_aggregate.py"):
        shutil.copy(ROOT / "scripts" / s, ds / "code/scripts" / s)
    (ds / "dataset-metadata.json").write_text(json.dumps(
        {"title": "MayaZ v2diag code", "id": f"{USER}/mayaz-v2diag-code", "licenses": [{"name": "other"}],
         "isPrivate": True}))
    runner = (ROOT / "kaggle/v2diag/run_v2diag.py").read_text()
    for name, st in STAGES.items():
        k = ROOT / f"data/kaggle/v2diag_{name}"
        if k.exists():
            shutil.rmtree(k)
        k.mkdir(parents=True)
        job = {key: v for key, v in st.items() if key not in ("sources", "kernels")} | {"pip": PIP}
        (k / "run_v2diag.py").write_text(runner.replace("JOB = {}  # replaced by scripts/kaggle_stage_v2diag.py",
                                                        f"JOB = {json.dumps(job)}"))
        (k / "kernel-metadata.json").write_text(json.dumps({
            "id": f"{USER}/mayaz-v2diag-{name}", "title": f"mayaz-v2diag-{name}", "code_file": "run_v2diag.py",
            "language": "python", "kernel_type": "script", "is_private": True, "enable_gpu": False,
            "enable_internet": True, "dataset_sources": [f"{USER}/{s}" for s in st["sources"]],
            "competition_sources": [], "kernel_sources": st["kernels"], "model_sources": []}, indent=1))
    print("staged", ", ".join(STAGES))


if __name__ == "__main__":
    main()
