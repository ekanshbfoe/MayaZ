"""Stage one V2 generation as a single fused Kaggle kernel (kaggle/v2gen/run_v2gen.py): parallel Step-0 training on
every GPU, with Gate 1, JevBench and the ratchet against the current best run in the same kernel.

Usage: python scripts/kaggle_stage_v2gen.py --gen g3 --cands research/v2-17m/generations/g3.json [--data]
           [--tier mayaz-32m] [--best research/v2-17m/best.json] [--floor research/v2-17m/noise_floor.json]
           [--limit N] [--no-jevbench]
Always rebuilds the private code dataset (mayaz-v2-code) so that best/ holds the current M_{N-1}: its Gate 1
predictions, its JevBench run (results.jsonl, memory.json) and the noise floor. Then:
       kaggle datasets version -p data/kaggle/v2_code -r zip -m MSG
       kaggle datasets version -p data/kaggle/v2_17m_data -r zip -m MSG   (with --data)
       kaggle kernels push -p data/kaggle/v2gen_<gen>
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_tspec = importlib.util.spec_from_file_location("mayaz_tiers", ROOT / "src/mayaz/tiers.py")
tiers = importlib.util.module_from_spec(_tspec)
_tspec.loader.exec_module(tiers)  # no PYTHONPATH needed: the stagers run from a bare checkout
gate = _load("kaggle_stage_v2gate")
train = _load("kaggle_stage_v2train")


def proxy_job(tier: str) -> dict:
    """Fable G32-1 G1: the proxy set the kernel scores each run on. 17M: the code package's proxy/ (the default);
    above it, the tier's set from its private dataset (32M: proxy-dev-32), so selection never reads the 17M set."""
    ps = tiers.proxy_set(tier)
    if not ps["dataset"]:
        return {}
    return {"proxy": {"glob": f"**/proxy/{ps['prefix']}_A.jsonl", "prefix": ps["prefix"]},
            "datasets": [ps["dataset"]]}


def stage_best(code: Path, best: dict, floor: Path, tier: str = "mayaz-17m") -> None:
    tiers.check_best_tier(best, tier)  # Fable G32-1 G7: never ratchet a generation against another tier's baseline
    b = code / "code/best"
    b.mkdir(parents=True, exist_ok=True)
    shutil.copy(ROOT / best["gate1_preds"], b / "gate1_preds.jsonl")
    (b / "jev").mkdir(exist_ok=True)
    for f in ("results.jsonl", "memory.json"):
        if (ROOT / best["jev_run"] / f).exists():
            shutil.copy(ROOT / best["jev_run"] / f, b / "jev" / f)
    shutil.copy(floor, b / "noise_floor.json")
    (b / "best.json").write_text(json.dumps(best, indent=1))
    # seed baseline + JevBench anchor for the in-kernel recipe ratchet (rev. 2; the judge reuses its output)
    for name, runs in (("seeds", [(x["id"], x["gate1_preds"], x["jev_run"]) for x in best.get("seeds") or []]),
                       ("anchor", [(f"a{i}", None, r) for i, r in enumerate(best.get("anchor_jev") or [])])):
        for rid, preds, jev in runs:
            d = b / name / rid
            (d / "jev").mkdir(parents=True, exist_ok=True)
            if preds:
                shutil.copy(ROOT / preds, d / "gate1_preds.jsonl")
            for f in ("results.jsonl", "memory.json"):
                if (ROOT / jev / f).exists():
                    shutil.copy(ROOT / jev / f, d / "jev" / f)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen", required=True)
    ap.add_argument("--cands", required=True)
    ap.add_argument("--data", action="store_true")
    ap.add_argument("--best", help="default <research dir of --tier>/best.json")
    ap.add_argument("--floor", help="default <research dir of --tier>/noise_floor.json (must exist)")
    ap.add_argument("--data-dir", default=tiers.DATA_DIR, help="training files and their report_<stem>.json")
    ap.add_argument("--data-ds", default="mayaz-v2-17m-data", help="Kaggle dataset holding the training files")
    ap.add_argument("--data-marker", default="v2_17m_report.json", help="file that locates --data-ds on the kernel")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--no-jevbench", action="store_true")
    ap.add_argument("--tier", default="mayaz-17m", help="release folder / evaluator tier, e.g. mayaz-32m")
    ap.add_argument("--backbone", default=None, help="HF id; default the 17M backbone of scripts/kaggle_stage_train")
    ap.add_argument("--backbone-revision", default=None)
    ap.add_argument("--export-chunk", default="", help="q_chunk,l_max: export the chunked-attention graph")
    a = ap.parse_args()
    res = ROOT / tiers.research_dir(a.tier)
    a.best, a.floor = a.best or str(res / "best.json"), a.floor or str(res / "noise_floor.json")
    if not Path(a.floor).exists():  # Fable G32-1 G4: no silent fallback to another tier's floor
        raise SystemExit(f"no noise floor at {a.floor}")
    code = ROOT / "data/kaggle/v2_code"
    gate.build_code(code)
    # Fable C8: tests ship wholesale, scripts selectively - a test importing an unshipped script must skip, or the
    # kernel's preflight dies in collection (g15 v1); collect the staged package here first (collection only)
    r = subprocess.run([sys.executable, "-m", "pytest", "--collect-only", "-q", "-p", "no:cacheprovider", "-m", "gpu",
                        "tests/model", "tests/train"], cwd=code / "code", capture_output=True, text=True,
                       env={**os.environ, "PYTHONPATH": str(code / "code/src"), "PYTHONDONTWRITEBYTECODE": "1"})
    if r.returncode not in (0, 5):  # 5 = nothing selected
        raise SystemExit("staged package fails test collection:\n" + r.stdout[-3000:])
    best = json.loads(Path(a.best).read_text())
    stage_best(code, best, Path(a.floor), a.tier)
    cands = json.loads((ROOT / a.cands).read_text())
    if a.data:
        train.stage_data({c.get("train_file", "train.jsonl") for c in cands})
    for c in cands:  # Fable B12 / S9d: the training file's sha travels with the candidate into generation.json
        rep = ROOT / a.data_dir / f"report_{Path(c.get('train_file', 'train.jsonl')).stem}.json"
        if not rep.exists() and a.tier != "mayaz-17m":  # Fable G32-1 G7: the sha must not go null silently
            raise SystemExit(f"{c['cid']}: no data report {rep.relative_to(ROOT)}")
        sha = json.loads(rep.read_text()).get("sha256") if rep.exists() else None
        c["train_sha256"] = sha if isinstance(sha, str) else (sha or {}).get("train")
    if any(c.get("contrast", {}).get("metric") == "yesno_dev_bal_acc" for c in cands) and not (
            code / "code/yesno/yesno_dev_A.jsonl").exists():
        raise SystemExit("a candidate's contrast reads the yes/no dev set, which is not built (data/yesno_dev)")
    by_recipe = all(c.get("recipe") for c in cands)
    seen: dict[str, str] = {}
    for c in cands:  # P2: the kernel groups by recipe name, the judge by (name, config); they must agree
        key = json.dumps({k: c.get(k, {} if k not in ("train_file", "probe") else None)
                          for k in ("train_file", "train", "render", "probe")}, sort_keys=True)
        if c.get("recipe") and seen.setdefault(c["recipe"], key) != key:
            raise SystemExit(f"recipe {c['recipe']!r} names more than one config")
    if by_recipe and len(best.get("seeds") or []) < 2:
        raise SystemExit("recipe candidates need best.json 'seeds' (>= 2 baseline runs) for the in-kernel ratchet")
    job = {"backbone": a.backbone or train.BACKBONE,
           "backbone_revision": a.backbone_revision if a.backbone else train.BACKBONE_REVISION, "by_recipe": by_recipe,
           "tier": a.tier, "export_chunk": a.export_chunk, "data_marker": a.data_marker,
           "cands": cands, "best_id": best["id"], "pip": gate.PIP, "limit": a.limit,
           "jevbench": not a.no_jevbench, "jevbench_sha": gate.JEVBENCH_SHA, **proxy_job(a.tier)}
    k = ROOT / f"data/kaggle/v2gen_{a.gen}"
    if k.exists():
        shutil.rmtree(k)
    k.mkdir(parents=True)
    runner = (ROOT / "kaggle/v2gen/run_v2gen.py").read_text()
    marker = "JOB = {}  # replaced by scripts/kaggle_stage_v2gen.py"
    assert marker in runner
    (k / "run_v2gen.py").write_text(runner.replace(marker, f"JOB = {job!r}"))
    (k / "kernel-metadata.json").write_text(json.dumps({
        "id": f"{gate.USER}/mayaz-v2-gen-{a.gen}", "title": f"mayaz-v2-gen-{a.gen}", "code_file": "run_v2gen.py",
        "language": "python", "kernel_type": "script", "is_private": True, "enable_gpu": True,
        "enable_internet": True, "dataset_sources": [f"{gate.USER}/{gate.CODE_DS}", f"{gate.USER}/{a.data_ds}",
                                                    *(f"{gate.USER}/{d}" for d in job.get("datasets", []))],
        "competition_sources": [], "kernel_sources": [], "model_sources": []}, indent=1))
    print("staged", k, [c["cid"] for c in cands], "against", best["id"])


if __name__ == "__main__":
    main()
