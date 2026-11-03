"""TPU teacher feasibility smoke (roadmap §1.2 / §1.4): can Kaggle's TPU v5e-8 serve a 32B teacher for soft targets?

One-shot kernel, no Kaggle credentials (the persistent worker needs a KAGGLE_API_TOKEN secret attached to its
notebook, which it does not have yet). Steps, each logged to /kaggle/working/smoke.json as it completes:
  1. environment: chips, host RAM, free disk per mount;
  2. vLLM-TPU in its own venv (the image's torch_xla stays untouched);
  3. the teacher (bf16, tensor-parallel over every chip) loaded once; load time;
  4. N training items (r9, sampled by salted hash; training items only, never a protected set): one forward pass
     each, one token, log-probabilities over the option letters (choice / score) or Yes / No (noul), raw prompt
     (no chat template: the roadmap's primary variant); prompt tokens / s, parse rate, argmax accuracy vs gold.
No calibration and no permutation averaging here: this measures fit and throughput, nothing feeds training.
"""
from __future__ import annotations

import glob
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time

JOB = {}  # replaced at staging: model, n_items, max_model_len, fallback_model
OUT = "/kaggle/working"
VENV = "/tmp/vllm"
REPORT = {"started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "job": JOB}
T0 = time.time()


def log(*a):
    print(f"[smoke] [{time.time() - T0:7.0f}s]", *a, flush=True)


def save():
    json.dump(REPORT, open(f"{OUT}/smoke.json", "w"), indent=1)


def env_step():
    disks = {}
    for m in ("/", "/kaggle/working", "/tmp", "/kaggle/temp", "/dev/shm"):
        if os.path.exists(m):
            u = shutil.disk_usage(m)
            disks[m] = {"free_gb": round(u.free / 2**30, 1), "total_gb": round(u.total / 2**30, 1)}
    mem = {ln.split(":")[0]: ln.split(":")[1].strip() for ln in open("/proc/meminfo") if ln.startswith(("MemTotal",
                                                                                                      "MemAvailable"))}
    REPORT["env"] = {"disks": disks, "mem": mem, "accel": len(glob.glob("/dev/accel*")), "python": sys.version}
    log("env", REPORT["env"])
    save()


def install_step():
    t = time.time()
    subprocess.run([sys.executable, "-m", "venv", VENV], check=True)
    r = subprocess.run(f"{VENV}/bin/pip install -q --upgrade pip && {VENV}/bin/pip install -q vllm-tpu",
                       shell=True, capture_output=True, text=True)
    REPORT["install"] = {"rc": r.returncode, "s": round(time.time() - t), "tail": (r.stdout + r.stderr)[-3000:]}
    v = subprocess.run([f"{VENV}/bin/python", "-c", "import vllm; print(vllm.__version__)"], capture_output=True,
                       text=True)
    REPORT["install"]["vllm"] = (v.stdout or v.stderr).strip()[-500:]
    log("install", REPORT["install"]["rc"], REPORT["install"]["vllm"])
    save()
    return r.returncode == 0 and v.returncode == 0


def sample_items(n: int) -> str:
    src = glob.glob("/kaggle/input/**/train_r9_nodrop.jsonl", recursive=True)[0]
    items = [json.loads(x) for x in open(src)]
    rank = lambda it: hashlib.sha1(f"tpu-smoke|{it['id']}".encode()).hexdigest()  # noqa: E731
    want = {"choice": n // 2, "noul": n // 4, "score": n - n // 2 - n // 4}
    out = []
    for t, k in want.items():
        pool = sorted((it for it in items if it["type"] == t and 2 <= len(it["options"]) <= 26), key=rank)
        out += pool[:k]
    p = "/tmp/smoke_items.jsonl"
    with open(p, "w") as f:
        for it in out:
            f.write(json.dumps(it) + "\n")
    REPORT["items"] = {"n": len(out), "by_type": {t: sum(it["type"] == t for it in out) for t in want}}
    return p


SCORER = r'''
import json, math, sys, time
items_path, model, tp, max_len, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
from vllm import LLM, SamplingParams
LET = [chr(65 + i) for i in range(26)]
def prompt(it):
    q = it["question"].strip()
    if it["type"] == "noul":
        return f"{it['state']}\n\nStatement: {q}\n\nDoes the statement hold? Answer Yes or No.\nAnswer:", ["Yes", "No"]
    opts = "\n".join(f"{LET[i]}. {o.get('text') or o.get('description') or o['key']}"
                     for i, o in enumerate(it["options"]))
    ask = "Answer with the letter of the best option."
    return f"{it['state']}\n\nQuestion: {q}\n\nOptions:\n{opts}\n\n{ask}\nAnswer:", LET[:len(it["options"])]
t = time.time()
llm = LLM(model=model, tensor_parallel_size=tp, max_model_len=max_len, dtype="bfloat16", enable_prefix_caching=True)
load_s = time.time() - t
tok = llm.get_tokenizer()
items = [json.loads(x) for x in open(items_path)]
prompts, labels = zip(*(prompt(it) for it in items))
ids = [[tok.encode(" " + l, add_special_tokens=False)[-1] for l in ls] for ls in labels]
n_tok = sum(len(tok.encode(p)) for p in prompts)
restricted = True
t = time.time()
try:
    sps = [SamplingParams(max_tokens=1, temperature=0.0, logprobs=len(i), allowed_token_ids=i) for i in ids]
    outs = llm.generate(list(prompts), sps)
except Exception as e:
    restricted = False
    print("allowed_token_ids failed:", repr(e)[:300], flush=True)
    outs = llm.generate(list(prompts), SamplingParams(max_tokens=1, temperature=0.0, logprobs=20))
gen_s = time.time() - t
rows, ok, correct = [], 0, 0
for it, ls, i, o in zip(items, labels, ids, outs):
    lp = o.outputs[0].logprobs[0] if o.outputs and o.outputs[0].logprobs else {}
    z = [lp[j].logprob if j in lp else None for j in i]
    parsed = all(x is not None for x in z) if restricted else sum(x is not None for x in z) >= 2
    keys = [o_["key"] for o_ in it["options"]] if it["type"] != "noul" else ["true", "false"]
    if parsed:
        ok += 1
        zz = [x if x is not None else -1e4 for x in z]
        pred = keys[max(range(len(zz)), key=lambda k: zz[k])]
        correct += pred == it["gold"]
    rows.append({"id": it["id"], "type": it["type"], "keys": keys, "z": z, "gold": it["gold"]})
json.dump({"load_s": load_s, "gen_s": gen_s, "prompt_tokens": n_tok, "tok_per_s": n_tok / gen_s,
           "items_per_s": len(items) / gen_s, "restricted": restricted, "parsed": ok, "n": len(items),
           "acc_parsed": correct / max(1, ok), "rows": rows}, open(out, "w"))
print("done", load_s, gen_s, ok, correct, flush=True)
'''


def score_step(model: str, items: str) -> dict:
    sp = "/tmp/score.py"
    open(sp, "w").write(SCORER)
    out = f"{OUT}/score_{model.split('/')[-1]}.json"
    t = time.time()
    lp = f"{OUT}/score_{model.split('/')[-1]}.log"  # streamed, so a timeout or crash still leaves the log
    with open(lp, "w") as lf:
        try:
            rc = subprocess.run([f"{VENV}/bin/python", "-u", sp, items, model, "8", str(JOB["max_model_len"]), out],
                                stdout=lf, stderr=subprocess.STDOUT, timeout=JOB.get("score_timeout_s", 10800),
                                env={**os.environ, "HF_HOME": JOB.get("hf_home", "/tmp/hf")}).returncode
        except subprocess.TimeoutExpired:
            rc = "timeout"
    tail = open(lp).read()[-2500:]
    print(tail, flush=True)
    res = {"rc": rc, "wall_s": round(time.time() - t), "tail": tail}
    if rc == 0:
        d = json.load(open(out))
        res.update({k: v for k, v in d.items() if k != "rows"})
    log("score", model, {k: v for k, v in res.items() if k != "tail"})
    return res


def main():
    os.makedirs(OUT, exist_ok=True)
    env_step()
    if not install_step():
        return
    items = sample_items(JOB["n_items"])
    save()
    REPORT["score"] = {}
    for m in (JOB["model"], JOB.get("fallback_model")):
        if not m:
            continue
        REPORT["score"][m] = score_step(m, items)
        save()
        if REPORT["score"][m]["rc"] == 0:
            break
    REPORT["wall_s"] = round(time.time() - T0)
    save()


if __name__ == "__main__":
    main()
