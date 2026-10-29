"""Kaggle job (CPU): the g20-nodrop greedy soup (engineer request 2026-10-29). Evaluation only, no training.

1. scripts/soup_v2.py on the four g20-nodrop seeds (s4-s7, head_seed 0, from the mayaz-v2-gen-g20 output): the
   roadmap's Phase 6 greedy rule - ingredients ranked by their own proxy-dev half A score, each kept only if the
   uniform average's half-A score does not drop; half B read once.
2. scripts/soup_release.py: fp32 ONNX + parity + calib-dev temperatures, as every candidate release.
3. scripts/mayaz_predict_items.py on calib-holdout and calib-dev through the served path (the same path that gave
   g20-nodrop-s5 / -s4 their .7637 tie), then accuracy and exact McNemar against those two seeds' stored holdout
   predictions (mayaz-v2laya-mayaz-s5 / -s4 outputs).
Writes /kaggle/working/soup/{soup.pt, soup.json, mayaz-17m/...} and soup_result.json.
"""
import glob
import json
import math
import os
import subprocess
import sys
import time

T0 = time.time()
WORK, INPUT = "/kaggle/working", "/kaggle/input"
PY = sys.executable
SEEDS = ("g20-nodrop-s4", "g20-nodrop-s5", "g20-nodrop-s6", "g20-nodrop-s7")
PIP = ["onnxruntime==1.23.2", "tokenizers==0.23.3", "fastapi==0.141.1", "uvicorn==0.52.4"]
TIE = 0.7637


def log(*a):
    print(f"[v2soup] [{time.time() - T0:6.0f}s]", *a, flush=True)


def one(pattern):
    hits = sorted(glob.glob(pattern, recursive=True))
    if not hits:
        raise SystemExit(f"[v2soup] not found: {pattern}")
    return hits[0]


def sh(cmd, env):
    log("$", cmd)
    if subprocess.run(cmd, shell=True, env=env).returncode:
        raise SystemExit(f"command failed: {cmd}")


def rows(path_glob, set_name):
    out = {}
    for f in sorted(glob.glob(path_glob, recursive=True)):
        for line in open(f):
            r = json.loads(line)
            if r.get("set") == set_name:
                out[r["id"]] = r
    return out


def mcnemar(a, b):
    b10 = sum(1 for x, y in zip(a, b, strict=True) if x and not y)
    b01 = sum(1 for x, y in zip(a, b, strict=True) if y and not x)
    n, k = b10 + b01, min(b10, b01)
    return {"ref_only": b10, "soup_only": b01,
            "p": 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)}


code = os.path.dirname(os.path.dirname(one(f"{INPUT}/**/scripts/soup_v2.py")))
env = {**os.environ, "PYTHONPATH": f"{code}/src:{code}/server:{code}", "PYTHONDONTWRITEBYTECODE": "1",
       "OMP_NUM_THREADS": "4"}
sh(f"{PY} -m pip install -q " + " ".join(PIP), env)
ckpts = [one(f"{INPUT}/**/gen/cands/{s}/ckpt.pt") for s in SEEDS]
dev = one(f"{INPUT}/**/mayaz-v2-17m-data/**/calib_dev.jsonl")
hold = one(f"{INPUT}/**/v1/calib_holdout.jsonl")
soup = f"{WORK}/soup"
sh(f"{PY} {code}/scripts/soup_v2.py {' '.join(ckpts)} --proxy {code}/proxy --out {soup} --device cpu", env)
sh(f"{PY} {code}/scripts/soup_release.py --soup {soup}/soup.pt --calib-dev {dev} --out {soup}/mayaz-17m", env)
procs = []
for s in range(4):
    cmd = (f"{PY} {code}/scripts/mayaz_predict_items.py --items calib_holdout={hold} calib_dev={dev} "
           f"--release {soup}/mayaz-17m --shard {s} --n-shards 4 --out {WORK}/preds/soup_s{s}.jsonl")
    procs.append(subprocess.Popen(cmd, shell=True, env={**env, "OMP_NUM_THREADS": "1"}))
if any(p.wait() for p in procs):
    raise SystemExit("soup scoring failed")

items = {json.loads(x)["id"]: json.loads(x) for x in open(hold)}
devs = {json.loads(x)["id"]: json.loads(x) for x in open(dev)}
mine = rows(f"{WORK}/preds/soup_s*.jsonl", "calib_holdout")
mine_dev = rows(f"{WORK}/preds/soup_s*.jsonl", "calib_dev")
assert set(mine) == set(items) and set(mine_dev) == set(devs), "soup predictions incomplete"
ids = sorted(items)
corr = [int(mine[i]["choice"] == items[i]["gold"]) for i in ids]
res = {"soup": json.load(open(f"{soup}/soup.json")), "parity": json.load(open(f"{soup}/mayaz-17m/parity.json")),
       "calib_holdout": {"n": len(ids), "correct": sum(corr), "accuracy": sum(corr) / len(ids)},
       "calib_dev": {"accuracy": sum(int(mine_dev[i]["choice"] == devs[i]["gold"]) for i in devs) / len(devs)},
       "tie_to_beat": TIE, "vs_seeds": {}}
for s in ("g20-nodrop-s5", "g20-nodrop-s4"):
    ref = rows(f"{INPUT}/**/preds/{s}_s*.jsonl", "calib_holdout")
    if set(ref) != set(ids):
        res["vs_seeds"][s] = "missing reference predictions"
        continue
    rc = [int(ref[i]["choice"] == items[i]["gold"]) for i in ids]
    res["vs_seeds"][s] = {"accuracy": sum(rc) / len(ids), "correct": sum(rc), **mcnemar(rc, corr)}
res["verdict"] = "above tie" if res["calib_holdout"]["accuracy"] > TIE else (
    "equal to tie" if abs(res["calib_holdout"]["accuracy"] - TIE) < 5e-5 else "below tie")
json.dump(res, open(f"{WORK}/soup_result.json", "w"), indent=1)
log(json.dumps({k: res[k] for k in ("calib_holdout", "calib_dev", "vs_seeds", "verdict")}))
log("kept", res["soup"].get("kept"))
