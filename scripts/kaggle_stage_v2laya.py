"""Stage the V2-vs-Laya evaluation (engineer request 2026-10-29; doc/eval/V2_VS_LAYA.md) as six private kernels
running kaggle/v2laya/run_v2laya.py. Evaluation only: no training anywhere.

Usage: python scripts/kaggle_stage_v2laya.py [--limit N]
  mayaz-v2laya-gpu-a / -gpu-b   Laya on T4 x2, shards 0-1 / 2-3 of 4 (one process per GPU)
  mayaz-v2laya-gpu-bare         Laya on T4 x2 again on only the items with a bare option (Fable VL-5: such an option
                                now reaches Laya in English words); the report's rows for those items are replaced
  mayaz-v2laya-mayaz-s5 / -s4   the crowned g20-nodrop-s5 and its shadow g20-nodrop-s4, one process per CPU core
  mayaz-v2laya-laya-cpu         JevBench public-231 for Laya (laya_local, published setting) + 1-thread latency / RSS
  mayaz-v2laya-report           the aggregate report over the five above (push after they finish)
Rebuilds the private code dataset as kaggle_stage_v2gen.py does (best/ kept). Then:
       kaggle datasets version -p data/kaggle/v2_code -r zip -m MSG
       kaggle kernels push -p data/kaggle/v2laya_<name> [--accelerator NvidiaTeslaT4 for gpu-a / gpu-b]
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LAYA_VERSION = "0.3.3"  # the version behind Laya's published JevBench public-231 reading (.584)
LAYA_REVISION = "7b928d828b7b0e022f929d9bd2e44165aa270148"  # model.safetensors sha256 891102d3..., as on 2026-09-19
RELEASES = ("g20-nodrop-s5", "g20-nodrop-s4")
GEN_KERNEL = "mayaz-v2-gen-g20"
K0_KERNEL = "mayaz-v2diag-k0"


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def jobs(limit: int) -> dict[str, dict]:
    gate = _load("kaggle_stage_v2gate")
    base = {"laya_version": LAYA_VERSION, "laya_revision": LAYA_REVISION, "limit": limit, "heartbeat_s": 300}
    out = {f"gpu-{x}": {**base, "job": "laya_gpu", "shards": s, "n_shards": 4} for x, s in (("a", [0, 1]),
                                                                                          ("b", [2, 3]))}
    out["gpu-bare"] = {**base, "job": "laya_gpu", "shards": [0, 1], "n_shards": 2, "only_bare": True}  # VL-5
    for r in RELEASES:
        out[f"mayaz-{r.rsplit('-', 1)[1]}"] = {**base, "job": "mayaz_cpu", "release": r, "pip": gate.PIP}
    out["laya-cpu"] = {**base, "job": "laya_cpu", "jevbench_sha": gate.JEVBENCH_SHA, "latency_shards": 8}
    out["report"] = {**base, "job": "report", "pip": gate.PIP,
                     "models": {"laya": "laya_s*.jsonl", **{r: f"{r}_s*.jsonl" for r in RELEASES}},
                     "overrides": {"laya": "laya_bare_s*.jsonl"}}
    return out


def metadata(name: str, job: dict, user: str, code_ds: str) -> dict:
    srcs = [f"{user}/{K0_KERNEL}", f"{user}/{GEN_KERNEL}"]
    if job["job"] == "report":
        srcs += [f"{user}/mayaz-v2laya-{n}" for n in ("gpu-a", "gpu-b", "gpu-bare", "mayaz-s5", "mayaz-s4",
                                                       "laya-cpu")]
    return {"id": f"{user}/mayaz-v2laya-{name}", "title": f"mayaz-v2laya-{name}", "code_file": "run_v2laya.py",
            "language": "python", "kernel_type": "script", "is_private": True,
            "enable_gpu": job["job"] == "laya_gpu", "enable_internet": True,
            "dataset_sources": [f"{user}/{code_ds}", f"{user}/mayaz-v2-17m-data", f"{user}/mayaz-v2-cpu-input"],
            "competition_sources": [], "kernel_sources": srcs, "model_sources": []}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    gate, gen = _load("kaggle_stage_v2gate"), _load("kaggle_stage_v2gen")
    code = ROOT / "data/kaggle/v2_code"
    gate.build_code(code)
    gen.stage_best(code, json.loads((ROOT / "research/v2-17m/best.json").read_text()),
                   ROOT / "research/v2-17m/noise_floor.json")
    runner = (ROOT / "kaggle/v2laya/run_v2laya.py").read_text()
    marker = "JOB = {}  # replaced by scripts/kaggle_stage_v2laya.py"
    assert marker in runner
    for name, job in jobs(a.limit).items():
        k = ROOT / f"data/kaggle/v2laya_{name}"
        if k.exists():
            shutil.rmtree(k)
        k.mkdir(parents=True)
        (k / "run_v2laya.py").write_text(runner.replace(marker, f"JOB = {job!r}"))
        (k / "kernel-metadata.json").write_text(json.dumps(metadata(name, job, gate.USER, gate.CODE_DS), indent=1))
        print("staged", k.name, job["job"], job.get("shards") or job.get("release") or "")


if __name__ == "__main__":
    main()
