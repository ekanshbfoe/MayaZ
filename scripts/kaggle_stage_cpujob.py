"""Stage a CPU-only Kaggle job (kaggle/cpujob/run_cpujob.py): data builds, scans and model scoring that the local
machine must not run (engineer rule 2026-10-19).

Usage: python scripts/kaggle_stage_cpujob.py --job yesno|yesno_score|replay|replay_p1|p1check|p1parity|memcurve|
           memcap_verify|mix32|proxy32|lenprobe|lenprobe_gpu
           [--models g10-m1-s0,...] [--tier mayaz-32m]
Jobs:
  yesno        build the yes/no dev set (scripts/build_yesno_dev.py), then in parallel the B11/Q8 overlap scan of the
               current train file (scripts/scan_train_overlap.py, the new set included) and the baseline seeds'
               readings on it (scripts/proxy_eval.py --prefix yesno_dev); models come from their training kernels'
               outputs.
  yesno_score  only the readings, on the committed yes/no dev set shipped in the code package (code/yesno; Fable C1:
               g14's seeds).
  needle       the needle-in-filler block on train_r6_kd (scripts/build_needle_block.py, 2,500 views, engineer
               decisions 2026-10-20), then the B11 overlap scan of the new mix (the yes/no set included).
  pawspair     the paired PAWS block on train_r7_needle (scripts/build_paws_pairs.py, g19, engineer decision
               2026-10-24), then the B11 overlap scan of the new mix (the yes/no set included).
  proxy32      build proxy-dev-32 (scripts/build_proxy_dev_32.py; 32M roadmap D1) from the reserved eval-only
               sources, with the exact / near-duplicate drops against every protected file present on the kernel.
  replay       the server replay of synthetic shapes at the releases' own render config (scripts/replay_server.py;
               Fable C2/C11), alone on the kernel so latency is not shared.
  p1check      the P1 safety checks before it becomes the server default (engineer 2026-10-31), in parallel: a
               2,000-request drift replay per seed at max_positions 1,536, and answer parity (allocator_parity.py)
               per seed on calib-dev, the Gate 1 needle suite and proxy-dev-32 A.
  p1parity     the parity half of p1check alone, per seed and set group (needle / calib-dev + proxy-dev-32 A).
  memcurve     the release's peak memory by sequence length under P1 (Phase 0.5, for server/app/memcap.py).
  memcap_verify the server's dynamic token cap end to end under four memory limits (one server per limit).
  mix32        the 32M ~100k training mix on r9 (scripts/build_mix32.py), then its B11 overlap scan.
  lenprobe_gpu the length ceiling probe on Kaggle T4 x2 (onnxruntime-gpu): lengths 512-4,096, two seeds per GPU.
  replay_p1    the same replay served at render max_positions 1,536 (L_quality), deployed allocator against ONNX
               Runtime arena policy P1 (32M roadmap 0.4), so memory and latency are compared on one kernel.
Rebuilds the private code dataset (mayaz-v2-code, as kaggle_stage_v2gen.py does) and the input dataset
mayaz-v2-cpu-input (train_h3, the BoolQ raw split and V1's calib-dev / calib-holdout split, which no other private
dataset carries). Then:
       kaggle datasets version -p data/kaggle/v2_code -r zip -m MSG
       kaggle datasets create|version -p data/kaggle/v2_cpu_input -r zip -m MSG
       kaggle kernels push -p data/kaggle/cpujob_<job>
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import re
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


gen = _load("kaggle_stage_v2gen")
gate = gen.gate
CPU_INPUT = "mayaz-v2-cpu-input"
TRAIN = "train_r6_kd.jsonl"  # what g14 and Gen C train on
TIER = "mayaz-17m"  # set from --tier in main()


def build_cpu_input(out: Path) -> None:
    if out.exists():
        shutil.rmtree(out)
    (out / "raw/boolq").mkdir(parents=True)
    shutil.copy(ROOT / "data/mayaz_v2_17m/train_h3.jsonl", out / "train_h3.jsonl")
    shutil.copy(ROOT / "data/raw/boolq/test.parquet", out / "raw/boolq/test.parquet")
    (out / "v1").mkdir()
    for f in ("calib_dev.jsonl", "calib_holdout.jsonl"):  # newer than the mayaz-v1 dataset; holdout: keys only
        shutil.copy(ROOT / "data/mayaz_v1" / f, out / "v1" / f)
    (out / "dataset-metadata.json").write_text(json.dumps(
        {"title": "MayaZ v2 cpu input", "id": f"{gate.USER}/{CPU_INPUT}", "licenses": [{"name": "other"}],
         "isPrivate": True}))


def model_kernel(m: str) -> tuple[str, str]:
    """'<gen>/<cid>' names the generation kernel explicitly (g32-1c/g32-1-lr12e5-s2); a bare 17M cid implies it."""
    if "/" in m:
        g, cid = m.split("/", 1)
        return cid, f"{gate.USER}/mayaz-v2-gen-{g}"
    g = re.fullmatch(r"(g\d+)-.+", m)
    if not g or TIER != "mayaz-17m":
        raise SystemExit(f"model id {m!r}: use <gen>/<cid> (required above 17M)")
    return m, f"{gate.USER}/mayaz-v2-gen-{g[1]}"


def yesno_job(models: list[str]) -> tuple[dict, set[str]]:
    kernels, pats = set(), {}
    for i, m in enumerate(models):
        m, kid = model_kernel(m)
        models[i] = m
        kernels.add(kid)
        pats[m] = f"**/gen/cands/{m}/{TIER}/mayaz_fp32.onnx"
    workers = [models[i::3] for i in range(3)]
    score = [{"name": f"yesno_score_w{i}",
              "cmd": "{PY} scripts/proxy_eval.py --proxy {WORK}/yesno_dev --prefix yesno_dev --release "
                     + ",".join(f"{{MODELS}}/{m}/{TIER}" for m in part)
                     + " --out {WORK}/yesno_scores --threads 1 --max-temp 1000"}
             for i, part in enumerate(workers) if part]
    steps = [{"name": "build_yesno_dev",
              "cmd": "{PY} scripts/build_yesno_dev.py --jevbench {JB} --out {WORK}/yesno_dev"},
             {"parallel": [{"name": "scan_train_overlap",
                            "cmd": f"{{PY}} scripts/scan_train_overlap.py --train data/mayaz_v2_17m/{TRAIN} "
                                   "--jevbench {JB} --extra yesno_dev={WORK}/yesno_dev "
                                   f"--out {{WORK}}/scan_{TRAIN.removesuffix('.jsonl')}.json"}, *score]}]
    job = {"pip": ["onnxruntime==1.23.2", "tokenizers==0.23.3"], "jevbench_sha": gate.JEVBENCH_SHA,
           "v2_files": ["calib_dev.jsonl", "train_h3.jsonl", TRAIN], "raw_files": ["boolq/test.parquet"],
           "models": pats, "steps": steps}
    return job, kernels


def score_job(models: list[str]) -> tuple[dict, set[str]]:
    job, kernels = yesno_job(models)
    score = job["steps"][1]["parallel"][1:]
    for c in score:
        c["cmd"] = c["cmd"].replace("--proxy {WORK}/yesno_dev", "--proxy {CODE}/yesno")
    return {**job, "v2_files": ["calib_dev.jsonl", "train_h3.jsonl"], "steps": [{"parallel": score}]}, kernels


def replay_job(models: list[str]) -> tuple[dict, set[str]]:
    job, kernels = yesno_job(models)
    rels = ",".join(f"{{MODELS}}/{m}/{TIER}" for m in models)
    steps = [{"name": "replay_server",
              "cmd": f"{{PY}} scripts/replay_server.py --release {rels} --pool data/mayaz_v2_17m/{TRAIN} "
                     "--out {WORK}/replay/replay.json"}]
    return {**job, "pip": [*job["pip"], "fastapi==0.141.1", "uvicorn==0.52.4"],
            "v2_files": ["calib_dev.jsonl", "train_h3.jsonl", TRAIN], "steps": steps}, kernels


def replay_p1_job(models: list[str]) -> tuple[dict, set[str]]:
    job, kernels = replay_job(models)
    job["steps"][0]["cmd"] = job["steps"][0]["cmd"].replace(
        " --out ", " --variants deployed,p1 --max-positions 1536 --out ")
    return job, kernels


def needle_job(models: list[str]) -> tuple[dict, set[str]]:
    job, _ = yesno_job(models)
    steps = [{"name": "build_needle_block",
              "cmd": f"{{PY}} scripts/build_needle_block.py --train data/mayaz_v2_17m/{TRAIN} --n 2500 "
                     "--out {WORK}/mix"},
             {"name": "scan_train_overlap",
              "cmd": "{PY} scripts/scan_train_overlap.py --train {WORK}/mix/train_r7_needle.jsonl --jevbench {JB} "
                     "--extra yesno_dev={CODE}/yesno --out {WORK}/scan_train_r7_needle.json"}]
    return {**job, "v2_files": ["calib_dev.jsonl", "train_h3.jsonl", TRAIN], "models": {}, "steps": steps}, set()


def pawspair_job(models: list[str]) -> tuple[dict, set[str]]:
    job, _ = yesno_job(models)
    src = "train_r7_needle.jsonl"
    steps = [{"name": "build_paws_pairs",
              "cmd": f"{{PY}} scripts/build_paws_pairs.py --train data/mayaz_v2_17m/{src} --out {{WORK}}/mix"},
             {"name": "scan_train_overlap",
              "cmd": "{PY} scripts/scan_train_overlap.py --train {WORK}/mix/train_r8_pawspair.jsonl --jevbench {JB} "
                     "--extra yesno_dev={CODE}/yesno --out {WORK}/scan_train_r8_pawspair.json"}]
    return {**job, "v2_files": ["calib_dev.jsonl", "train_h3.jsonl", src], "models": {}, "steps": steps}, set()


def nodrop_job(models: list[str]) -> tuple[dict, set[str]]:
    job, _ = yesno_job(models)
    src = "train_r8_pawspair.jsonl"
    steps = [{"name": "build_nodrop",
              "cmd": f"{{PY}} scripts/build_nodrop.py --train data/mayaz_v2_17m/{src} "
                     "--h3 data/mayaz_v2_17m/train_h3.jsonl --out {WORK}/mix"},
             {"name": "scan_train_overlap",
              "cmd": "{PY} scripts/scan_train_overlap.py --train {WORK}/mix/train_r9_nodrop.jsonl --jevbench {JB} "
                     "--extra yesno_dev={CODE}/yesno --out {WORK}/scan_train_r9_nodrop.json"}]
    return {**job, "v2_files": ["calib_dev.jsonl", "train_h3.jsonl", src], "models": {}, "steps": steps}, set()


def proxy32_job(models: list[str]) -> tuple[dict, set[str]]:
    job, _ = yesno_job(models)
    steps = [{"name": "build_proxy_dev_32",
              "cmd": "{PY} scripts/build_proxy_dev_32.py --jevbench {JB} "
                     "--train data/mayaz_v2_17m/train_r9_nodrop.jsonl --out {WORK}/proxy32"}]
    return {**job, "v2_files": ["calib_dev.jsonl", "train_r9_nodrop.jsonl"], "models": {}, "steps": steps}, set()


PROXY32_LINKS = {f"data/mayaz_v2_32m/proxy_dev_32_{h}.jsonl": f"**/proxy/proxy_dev_32_{h}.jsonl" for h in "AB"}


def lenprobe_job(models: list[str]) -> tuple[dict, set[str]]:
    """32M roadmap §4.1 step 1 (Fable G32-1 G9): the incumbent's seeds at serving lengths 512 / 1,024 / 1,536 on
    calib-dev, the Gate 1 needle suite and proxy-dev-32 (both halves), one process per seed."""
    job, kernels = yesno_job(models)
    rels = ",".join(f"{{MODELS}}/{m}/{TIER}" for m in models)
    sets = ("calib_dev=data/mayaz_v2_17m/calib_dev.jsonl,needle=data/gate1/suites/needle.jsonl,"
            "proxy32_A=data/mayaz_v2_32m/proxy_dev_32_A.jsonl,proxy32_B=data/mayaz_v2_32m/proxy_dev_32_B.jsonl")
    steps = [{"name": "length_probe",
              "cmd": f"{{PY}} scripts/length_probe.py --release {rels} --sets {sets} --lengths 512,1024,1536 "
                     f"--workers {len(models)} --out {{WORK}}/length_probe.json"}]
    return {**job, "v2_files": ["calib_dev.jsonl"], "raw_files": [], "steps": steps, "links": PROXY32_LINKS,
            "datasets": ["mayaz-proxy-dev-32"]}, kernels


PROBE_SETS = ("calib_dev=data/mayaz_v2_17m/calib_dev.jsonl,needle=data/gate1/suites/needle.jsonl,"
              "proxy32_A=data/mayaz_v2_32m/proxy_dev_32_A.jsonl,proxy32_B=data/mayaz_v2_32m/proxy_dev_32_B.jsonl")


def p1check_job(models: list[str]) -> tuple[dict, set[str]]:
    job, kernels = replay_job(models)
    sets = ",".join(PROBE_SETS.split(",")[:3])
    par = []
    for i, m in enumerate(models):
        rel = f"{{MODELS}}/{m}/{TIER}"
        par += [{"name": f"drift_{m}",
                 "cmd": f"{{PY}} scripts/replay_server.py --release {rel} --pool data/mayaz_v2_17m/{TRAIN} "
                        f"--variants p1 --max-positions 1536 --drift 2000 --port {8791 + i} "
                        f"--out {{WORK}}/drift_{m}/replay.json"},
                {"name": f"parity_{m}",
                 "cmd": f"{{PY}} scripts/allocator_parity.py --release {rel} --sets {sets} --max-positions 1536 "
                        f"--out {{WORK}}/parity_{m}.json"}]
    return {**job, "steps": [{"parallel": par}], "links": PROXY32_LINKS,
            "datasets": ["mayaz-proxy-dev-32"]}, kernels


def p1parity_job(models: list[str]) -> tuple[dict, set[str]]:
    """The p1check parity half alone (its first run lacked the script in the code package), one process per seed
    and set group so the long needle items do not hold the rest back."""
    job, kernels = replay_job(models)
    sets = PROBE_SETS.split(",")
    groups = {"needle": sets[1], "short": f"{sets[0]},{sets[2]}"}
    par = [{"name": f"parity_{m}_{g}",
            "cmd": f"{{PY}} scripts/allocator_parity.py --release {{MODELS}}/{m}/{TIER} --sets {sv} "
                   f"--max-positions 1536 --out {{WORK}}/parity_{m}_{g}.json"}
           for m in models for g, sv in groups.items()]
    return {**job, "steps": [{"parallel": par}], "links": PROXY32_LINKS,
            "datasets": ["mayaz-proxy-dev-32"]}, kernels


MEMCURVE_CELLS = ",".join(
    [f"{p}:2" for p in (128, 256, 384, 512, 768, 1024, 1280, 1536, 1792, 2048, 2560, 3072, 3584, 4096, 5120, 6144,
                        7168, 7936)] + [f"{p}:64" for p in (512, 1024, 1536, 2048, 3072, 4096, 5120)])


def memcurve_job(models: list[str]) -> tuple[dict, set[str]]:
    """32M roadmap 0.5 for the dynamic token cap (engineer 2026-10-31): peak VmHWM by rendered sequence length under
    ONNX Runtime arena policy P1, one fresh process per cell (scripts/microbench_onnx.py), 128 to ~7,900 tokens; one
    process per seed in parallel (each cell's peak is its own process's)."""
    job, kernels = replay_job(models)
    par = [{"name": f"memcurve_{m}",
            "cmd": f"MAYAZ_ORT_ALLOCATOR=p1 {{PY}} scripts/microbench_onnx.py "
                   f"--model {{MODELS}}/{m}/{TIER}/mayaz_fp32.onnx --cells {MEMCURVE_CELLS} "
                   "--max-tokens 10240 --runs 2 --no-scope "
                   f"--out {{WORK}}/memcurve/bench_{m}.json"} for m in models]
    return {**job, "steps": [{"parallel": par}]}, kernels


MEMCURVE_FILE = "memcurve_32m_chunked_fp32.json"  # research/v2-32m/, from the memcurve job (build_memcurve.py)


def memcap_verify_job(models: list[str]) -> tuple[dict, set[str]]:
    """End-to-end check of the dynamic token cap: the real server (P1, memcurve.json beside the model) under
    MAYAZ_MEM_LIMIT_MB 512 / 1,024 / 2,048 / 4,096, one server per limit in parallel, synthetic shapes up to the API's
    20,000-character state; each limit's peak must stay within 400/512 of it."""
    job, kernels = replay_job(models[:1])
    m = next(iter(job["models"]))  # the bare cid (yesno_job rewrites <gen>/<cid> in its own list)
    par = [{"name": f"memcap_{mb}",
            "cmd": f"{{PY}} scripts/replay_server.py --release {{MODELS}}/{m}/{TIER} "
                   f"--pool data/mayaz_v2_17m/{TRAIN} --variants '' --mem-limits {mb} "
                   f"--curve {{CODE}}/memcurve/{MEMCURVE_FILE} --chars 500,2000,8000,20000 --orders 2 --passes 1 "
                   f"--port {8800 + i} --out {{WORK}}/memcap_{mb}/replay.json"}
           for i, mb in enumerate((512, 1024, 2048, 4096))]
    return {**job, "steps": [{"parallel": par}]}, kernels


def mix32_job(models: list[str]) -> tuple[dict, set[str]]:
    """32M Phase 1.1 (engineer 2026-10-31): the ~100k mix (scripts/build_mix32.py) on r9, then the B11 overlap scan
    of the result against every protected set, proxy-dev-32 and the yes/no dev set included."""
    job, _ = yesno_job(models)
    r9, out = "train_r9_nodrop.jsonl", "{WORK}/mix32/train_r10_mix100k.jsonl"
    extra = "--extra proxy_dev_32=data/mayaz_v2_32m --extra yesno_dev={CODE}/yesno"
    musique = "$(find /kaggle/input -name musique_ans_v1.0_train.jsonl | head -1)"  # Kaggle unpacks the zip
    steps = [{"name": "find_musique", "cmd": f'test -s "{musique}"'},
             {"name": "build_mix32",
              "cmd": f"{{PY}} scripts/build_mix32.py --base data/mayaz_v2_17m/{r9} --jevbench {{JB}} "
                     f'--musique "{musique}" {extra} --out {{WORK}}/mix32'},
             {"name": "scan_train_overlap",
              "cmd": f"{{PY}} scripts/scan_train_overlap.py --train {out} --jevbench {{JB}} {extra} "
                     "--out {WORK}/mix32/scan_train_r10_mix100k.json"}]
    return {**job, "v2_files": ["calib_dev.jsonl", r9], "raw_files": [], "models": {}, "steps": steps,
            "links": PROXY32_LINKS, "datasets": ["mayaz-proxy-dev-32", "mayaz-musique-raw"]}, set()


def lenprobe_gpu_job(models: list[str]) -> tuple[dict, set[str]]:
    job, kernels = lenprobe_job(models)
    rels = ",".join(f"{{MODELS}}/{m}/{TIER}" for m in models)
    job["steps"] = [{"name": "length_probe_gpu",
                     "cmd": f"{{PY}} scripts/length_probe.py --release {rels} --sets {PROBE_SETS} "
                            f"--lengths 512,1024,1536,2048,3072,4096 --ep cuda --gpus 2 --workers {len(models)} "
                            "--out {WORK}/length_probe_gpu.json"}]
    return {**job, "gpu": True, "pip": ["onnxruntime-gpu==1.23.2", "tokenizers==0.23.3"]}, kernels


JEVLEN_LENGTHS = (4096,)  # v1 ran 512 / 1,536 / 4,096; 4,096 again after the static max_tokens fix


def jevlen_job(models: list[str]) -> tuple[dict, set[str]]:
    """Report only (engineer question 2026-10-31: what the 32M scores on JevBench at full context): setting C served
    at 512 / 1,536 / 4,096 positions (MAYAZ_MAX_POSITIONS, dynamic cap off), every seed; 512 repeats the anchor.
    Self-run on JevBench public items, unofficial; never selects."""
    job, kernels = replay_job(models)
    par = [{"name": f"jev_{m}_L{L}",
            "cmd": f"MAYAZ_MEMCAP=off MAYAZ_MAX_POSITIONS={L} {{PY}} scripts/jevbench_run.py --tier {TIER} "
                   f"--setting C --release {{MODELS}}/{m} --jevbench {{JB}} --port {8800 + 10 * i + j} "
                   f"--out-root {{WORK}}/jevlen/{m}_L{L}"}
           for i, m in enumerate(models) for j, L in enumerate(JEVLEN_LENGTHS)]
    return {**job, "steps": [{"parallel": par}]}, kernels


JOBS = {"yesno": yesno_job, "yesno_score": score_job, "replay": replay_job,
        "replay_p1": replay_p1_job, "p1check": p1check_job, "p1parity": p1parity_job, "memcurve": memcurve_job,
        "memcap_verify": memcap_verify_job, "mix32": mix32_job,
        "lenprobe_gpu": lenprobe_gpu_job,
        "needle": needle_job,
        "pawspair": pawspair_job, "nodrop": nodrop_job, "proxy32": proxy32_job,
        "lenprobe": lenprobe_job, "jevlen": jevlen_job}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--job", choices=sorted(JOBS), required=True)
    ap.add_argument("--models", default="g10-m1-s0,g10-m1-s1,g10-m1-s2,g10-m1-s3")
    ap.add_argument("--tier", default="mayaz-17m", help="release folder of --models, e.g. mayaz-32m (Fable G32-1 G6)")
    a = ap.parse_args()
    global TIER
    TIER = a.tier
    code = ROOT / "data/kaggle/v2_code"
    gate.build_code(code)
    res = ROOT / gen.tiers.research_dir(a.tier)
    gen.stage_best(code, json.loads((res / "best.json").read_text()), res / "noise_floor.json", a.tier)
    build_cpu_input(ROOT / "data/kaggle/v2_cpu_input")
    job, kernels = JOBS[a.job](a.models.split(","))
    job["tier"] = a.tier  # run_cpujob.py links <cid>/<tier>/ release folders
    k = ROOT / f"data/kaggle/cpujob_{a.job}"
    if k.exists():
        shutil.rmtree(k)
    k.mkdir(parents=True)
    runner = (ROOT / "kaggle/cpujob/run_cpujob.py").read_text()
    marker = "JOB = {}  # replaced by scripts/kaggle_stage_cpujob.py"
    assert marker in runner
    (k / "run_cpujob.py").write_text(runner.replace(marker, f"JOB = {job!r}"))
    (k / "kernel-metadata.json").write_text(json.dumps({
        "id": f"{gate.USER}/mayaz-v2-cpu-{a.job.replace('_', '-')}",
        "title": f"mayaz-v2-cpu-{a.job.replace('_', '-')}", "code_file": "run_cpujob.py",
        "language": "python", "kernel_type": "script", "is_private": True,
        "enable_gpu": bool(job.get("gpu")), "enable_tpu": False,
        **({"machine_shape": "NvidiaTeslaT4"} if job.get("gpu") else {}),
        "enable_internet": True,
        "dataset_sources": [f"{gate.USER}/{gate.CODE_DS}", f"{gate.USER}/mayaz-v2-17m-data", f"{gate.USER}/mayaz-v1",
                            f"{gate.USER}/{CPU_INPUT}", *(f"{gate.USER}/{d}" for d in job.get("datasets", []))],
        "competition_sources": [], "kernel_sources": sorted(kernels), "model_sources": []}, indent=1))
    print("staged", k, "| models", list(job["models"]), "| kernels", sorted(kernels))


if __name__ == "__main__":
    main()
