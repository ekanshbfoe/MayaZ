"""Stage the open-weight relabel job (V2.4): private dataset mayaz-relabel-<mode>-input + kernel mayaz-relabel-<mode>.

Usage:
  python scripts/kaggle_stage_relabel.py pilot                       # 240 stratified rows, Qwen3-14B nf4
  python scripts/kaggle_stage_relabel.py diagnose                    # raw answers, batching/dtype variants
  python scripts/kaggle_stage_relabel.py passA --model Qwen/Qwen3-14B [--quant nf4]
  python scripts/kaggle_stage_relabel.py passB --model ... --rows data/mayaz_v2_work/passB_rows.txt
  python scripts/kaggle_stage_relabel.py passB --model ... --pass-a RUN/<slug>_A.jsonl   # contested rows only
  python scripts/kaggle_stage_relabel.py generate --model ...   # data/mayaz_v2_work/gen/requests.jsonl
  python scripts/kaggle_stage_relabel.py verify --model ...     # blind pass A on gen/verify_requests.jsonl
Then: kaggle datasets create|version -p data/kaggle/relabel_input_<mode>
      kaggle kernels push -p data/kaggle/relabel_kernel_<mode>
Each mode has its own private dataset (mayaz-relabel-<mode>-input) and kernel, so jobs can run side by side.
verify also scores 240 real training rows with known gold (the pilot sample) as a control on the verifier.
passA rows = the relabel selection plus a 1,000-row stratified calibration sample of unselected training rows
(the teacher-temperature fit; calib splits are never sent). Candidates use the out-of-fold student and Kev-4B.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path

from mayaz.relabel.requests import build_request, stratified_sample

ROOT = Path(__file__).resolve().parents[1]
USER = os.environ.get("MAYAZ_KAGGLE_USER", "aclresearch")  # Kaggle account that owns datasets/kernels
def _ds(mode: str) -> str:
    return f"mayaz-relabel-{mode.lower()}-input"
PILOT_MODELS = [{"id": "Qwen/Qwen3-14B", "backend": "hf", "quant": "nf4"}]
CALIB_ROWS = 1000


def _jsonl(p: Path) -> list[dict]:
    return [json.loads(line) for line in open(p) if line.strip()]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["pilot", "diagnose", "passA", "passB", "generate", "verify"])
    ap.add_argument("--work", default="data/mayaz_v2_work")
    ap.add_argument("--oof", default="runs/oof")
    ap.add_argument("--teacher", default="data/interim/teacher/full/teacher_full.jsonl")
    ap.add_argument("--model", default=None)
    ap.add_argument("--backend", default="hf")
    ap.add_argument("--quant", default=None, choices=[None, "nf4", "int8"])
    ap.add_argument("--rows", default=None, help="passB: text file of row ids to judge")
    ap.add_argument("--pass-a", default=None, help="passB: judge the contested selected rows of this pass A")
    ap.add_argument("--judge-n", type=int, default=3, help="pass B samples per row (R4 needs >= 2)")
    ap.add_argument("--out", default="data/kaggle")
    a = ap.parse_args()
    work = ROOT / a.work
    if a.mode in ("generate", "verify"):
        if not a.model:
            raise SystemExit("--model is required")
        src = work / "gen" / ("requests.jsonl" if a.mode == "generate" else "verify_requests.jsonl")
        reqs = _jsonl(src)
        if a.mode == "verify":
            probes = _jsonl(work / "oof_probe.jsonl")
            reqs += [build_request(p, None, None) for p in stratified_sample(probes, 240, seed=1)]
        job = {"mode": "generate" if a.mode == "generate" else "passA",
               "models": [{"id": a.model, "backend": a.backend, "quant": a.quant}], "gen_temp": 0.9}
        _stage(a, reqs, job)
        return
    probes = _jsonl(work / "oof_probe.jsonl")
    kev = {t["row_id"]: t["probs"] for t in _jsonl(ROOT / a.teacher)}
    student = {}
    if (ROOT / a.oof / "oof_rows.jsonl").exists():
        for r in _jsonl(ROOT / a.oof / "oof_rows.jsonl"):
            student[r["row_id"]] = dict(zip(r["keys"], r["pred"], strict=True))
    by_row = {p["meta"]["row_id"]: p for p in probes}

    if a.mode == "diagnose":  # 2 rows per source from the pilot sample, incl. the misread dbpedia rows
        pilot = stratified_sample(probes, 240, seed=1)
        chosen = [p for s in sorted({p["source"] for p in pilot}) for p in [x for x in pilot if x["source"] == s][:2]]
        chosen += [p for p in pilot if p["state"].startswith(("Tabasco Cat", "Elysia maoria"))]
        job = {"mode": "diagnose", "models": [{"id": "Qwen/Qwen3-8B", "backend": "hf"}]}
    elif a.mode == "pilot":
        chosen = stratified_sample(probes, 240, seed=1)
        job = {"mode": "pilot", "models": PILOT_MODELS, "judge_rows": 60, "judge_n": 3, "judge_temp": 0.7}
    else:
        if not a.model:
            raise SystemExit("--model is required for passA/passB")
        if a.mode == "passA":
            sel = [json.loads(line)["row_id"] for line in open(work / "relabel_selection.jsonl")]
            calib = stratified_sample(probes, CALIB_ROWS, seed=2, exclude=set(sel))
            chosen = [by_row[r] for r in sel] + calib
            (work / "passA_calibration_rows.txt").write_text("".join(p["meta"]["row_id"] + "\n" for p in calib))
        else:
            if a.pass_a:
                a.rows = str(work / "passB_rows.txt")
                Path(a.rows).write_text("".join(r + "\n" for r in contested(work, ROOT / a.pass_a)))
            chosen = [by_row[r.strip()] for r in open(ROOT / a.rows) if r.strip()]
        if a.judge_n < 2:
            raise SystemExit("--judge-n must be >= 2 (R4 needs two judgements)")
        job = {"mode": a.mode, "models": [{"id": a.model, "backend": a.backend, "quant": a.quant}],
               "judge_n": a.judge_n, "judge_temp": 0.7}
    reqs = [build_request(p, student.get(p["meta"]["row_id"]), kev.get(p["meta"]["row_id"])) for p in chosen]
    _stage(a, reqs, job)


def contested(work: Path, pass_a: Path) -> list[str]:
    """Selected rows whose pass A argmax differs from gold, or that Cleanlab flagged (the judge is needed there)."""
    sel = {json.loads(line)["row_id"] for line in open(work / "relabel_selection.jsonl")}
    issues = {r["row_id"]: (r["issue"], r["gold"]) for r in _jsonl(work / "label_issues.jsonl")}
    out = []
    for r in _jsonl(pass_a):
        rid = r["row_id"]
        if rid in sel and rid in issues:
            issue, gold = issues[rid]
            if issue or max(r["probs"], key=r["probs"].get) != gold:
                out.append(rid)
    return sorted(out)


def _stage(a, reqs: list[dict], job: dict) -> None:
    ds = ROOT / a.out / f"relabel_input_{a.mode.lower()}"
    if ds.exists():
        shutil.rmtree(ds)
    ds.mkdir(parents=True)
    with open(ds / "requests.jsonl", "w") as f:
        for r in reqs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    shutil.copy(ROOT / "src/mayaz/relabel/prompts.py", ds / "prompts.py")
    (ds / "job.json").write_text(json.dumps(job))
    (ds / "dataset-metadata.json").write_text(json.dumps(
        {"title": f"MayaZ relabel {a.mode} input", "id": f"{USER}/{_ds(a.mode)}", "licenses": [{"name": "other"}],
         "isPrivate": True}))
    k = ROOT / a.out / f"relabel_kernel_{a.mode.lower()}"
    k.mkdir(parents=True, exist_ok=True)
    shutil.copy(ROOT / "kaggle/relabel/run_relabel.py", k)
    slug = f"mayaz-relabel-{a.mode.lower()}"
    (k / "kernel-metadata.json").write_text(json.dumps({
        "id": f"{USER}/{slug}", "title": slug, "code_file": "run_relabel.py", "language": "python",
        "kernel_type": "script", "is_private": True, "enable_gpu": True, "enable_internet": True,
        "dataset_sources": [f"{USER}/{_ds(a.mode)}"], "competition_sources": [], "kernel_sources": [],
        "model_sources": []},
        indent=1))
    print(f"staged {a.mode}: {len(reqs)} requests, job {job}")


if __name__ == "__main__":
    main()
