"""Kaggle job: MayaZ training on a free GPU.

Inputs (attached private datasets): mayaz-code (src/, tests/, scripts/, pyproject.toml, job.json) and the data
dataset: mayaz-v1 for job script "train", mayaz-v2-work (train, oof_probe, calib_dev) for "train_oof".
Pre-flight: the repo's GPU test tier (fp16 autocast stability, fp16 training steps) plus the renderer/loss tests;
any failure aborts before training. Outputs (/kaggle/working): run/ (metrics.json, ckpt_*.pt, summary.json,
failing_cases.json, val_predictions.jsonl, step_losses.json) or oof/ (oof_items.jsonl, oof_rows.jsonl, fold_*/,
summary.json), heldout/ (heldout_metrics.json, predictions/), preflight.log, train.log | eval.log.
Job scripts "evaluate_heldout" and "run_experiments" also attach mayaz-v1-baseline (the frozen checkpoint);
"run_experiments" reads mayaz-v2 (v1/ and v2/ folders) and writes exp/ (runs, soup, preds/).
"""
import glob
import json
import os
import shutil
import subprocess
import sys
import time

T0 = time.time()
WORK = "/kaggle/working"
CODE = "/kaggle/temp/mayaz"


def log(*a):
    print(f"[{time.time() - T0:7.0f}s]", *a, flush=True)


def sh(cmd, logfile=None, check=True):
    log("$", cmd)
    if logfile is None:
        return subprocess.run(cmd, shell=True, check=check)
    with open(logfile, "a") as f:
        p = subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for line in p.stdout:
            print(line, end="", flush=True)
            f.write(line)
        p.wait()
    if check and p.returncode:
        raise SystemExit(f"command failed ({p.returncode}): {cmd}")
    return p


code_src = os.path.dirname(glob.glob("/kaggle/input/**/job.json", recursive=True)[0])
shutil.copytree(code_src, CODE, dirs_exist_ok=True)
job = json.load(open(f"{CODE}/job.json"))
script = job.get("script", "train")
marker = {"train_oof": "oof_probe.jsonl", "run_experiments": "v1/train.jsonl",
          "teacher_logits": "v1/train.jsonl"}.get(script, "calib.jsonl")
data_dir = os.path.dirname(glob.glob(f"/kaggle/input/**/{marker}", recursive=True)[0])
if script == "run_experiments":
    data_dir = os.path.dirname(data_dir)  # the folder holding v1/ and the other data folders
log("job", job, "data", data_dir)
os.environ["PYTHONPATH"] = f"{CODE}/src:{CODE}"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

sh("nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv")
sh(f"{sys.executable} -m pip install -q tokenizers==0.23.3 pytest==9.1.1")  # token ids must match the repo pin
sh(f"{sys.executable} -c 'import torch, tokenizers, numpy; print(torch.__version__, torch.version.cuda, "
   f"tokenizers.__version__, numpy.__version__)'")

pre = f"{WORK}/preflight.log"
sh(f"cd {CODE} && {sys.executable} -m pytest -q -p no:cacheprovider -m gpu tests/model tests/train", pre)
sh(f"cd {CODE} && {sys.executable} -m pytest -q -p no:cacheprovider tests/model/test_render.py "
   f"tests/train/test_loss.py tests/train/test_data.py", pre)
log("pre-flight passed")

if script == "evaluate_heldout":
    ckpt = glob.glob(f"/kaggle/input/**/{job.get('ckpt_dataset', '')}*/ckpt_*.pt", recursive=True)[0]
    sh(f"cd {CODE} && {sys.executable} scripts/evaluate_heldout.py --ckpt {ckpt} --data {data_dir} "
       f"--out {WORK}/heldout --device cuda --token-budget {job.get('token_budget', 16384)}", f"{WORK}/eval.log")
    log("done")
    raise SystemExit(0)

from huggingface_hub import snapshot_download  # noqa: E402

backbone = snapshot_download(job.get("backbone", "jhu-clsp/ettin-encoder-32m"), local_dir="/kaggle/temp/backbone",
                             allow_patterns=["config.json", "*.bin", "*.safetensors"])
args = [f"--data {data_dir}", f"--backbone {backbone}", "--device cuda", f"--epochs {job.get('epochs', 3)}",
        f"--step-samples {job.get('step_samples', 64)}", f"--token-budget {job.get('token_budget', 16384)}"]
if script == "teacher_logits":
    ckpt = glob.glob(f"/kaggle/input/**/{job['ckpt_dataset']}*/ckpt_*.pt", recursive=True)[0]
    args = [f"--data {data_dir}", f"--teacher {ckpt}", f"--backbone {backbone}", f"--out {WORK}/teacher",
            "--device cuda", f"--token-budget {job.get('token_budget', 16384)}"]
elif script == "run_experiments":
    json.dump(job["runs"], open(f"{WORK}/runs_spec.json", "w"))
    ckpt = glob.glob("/kaggle/input/**/ckpt_*.pt", recursive=True)[0]
    args = [f"--root {data_dir}", f"--backbone {backbone}", f"--out {WORK}/exp", f"--runs {WORK}/runs_spec.json",
            f"--baseline {ckpt}", "--device cuda", f"--token-budget {job.get('token_budget', 16384)}"]
elif script == "train_oof":
    args += [f"--out {WORK}/oof", f"--folds {job.get('folds', 5)}"]
else:
    args += [f"--out {WORK}/run", f"--eval-every {job.get('eval_every', 20000)}"]
if job.get("max_steps"):
    args.append(f"--max-steps {job['max_steps']}")
sh(f"cd {CODE} && {sys.executable} scripts/{script}.py " + " ".join(args), f"{WORK}/train.log")
log("done")
