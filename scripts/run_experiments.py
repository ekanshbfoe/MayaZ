"""V2.8 (Kaggle): train several configurations in one job, greedy-soup them, and predict calib-dev / calib-holdout.

Usage: python scripts/run_experiments.py --root DATA --backbone B --out OUT --runs RUNS.json [--baseline ckpt.pt]
DATA holds v1/ and v2/ folders (train*.jsonl, calib_dev.jsonl, calib_holdout.jsonl). RUNS = [{"name", "data": "v1" |
"v2", "seed", "epochs", "extra": ["train_gen.jsonl"], "backbone": HF id (default: --backbone), "lr_encoder"}]. Each run
validates on calib_dev only; only its final checkpoint is kept. The greedy soup (scripts/soup.py, calib_dev) uses
the final checkpoints on the default backbone plus --baseline (a soup needs identical shapes).
Every candidate also gets calib_holdout predictions, written aside: selection (scripts/select_v2.py) reads calib_dev
only and opens the holdout file of the single winner.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import torch

from mayaz.model.decision import HeadConfig, MayaZ
from mayaz.model.encoder import EncoderConfig
from mayaz.model.render import TextEncoder
from mayaz.train.data import load_items, make_examples
from mayaz.train.evaluate import predict

HERE = Path(__file__).resolve().parent


def write_preds(ckpt: Path, items_path: Path, out: Path, device: str) -> None:
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    m = MayaZ(EncoderConfig(**ck["enc_cfg"]), HeadConfig(**ck["head_cfg"]))
    m.load_state_dict(ck["model"])
    m.to(device)
    ex = make_examples(load_items(items_path), TextEncoder())
    probs = predict(m, ex, device, fp16=device.startswith("cuda"))
    with open(out, "w") as f:
        for e, p in zip(ex, probs, strict=True):
            f.write(json.dumps({"id": e.item["id"], "keys": e.keys, "pred": p.round(6).tolist()}) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--backbone", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--runs", required=True)
    ap.add_argument("--baseline", default=None)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--token-budget", type=int, default=16384)
    a = ap.parse_args()
    root, out = Path(a.root), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    runs = json.loads(Path(a.runs).read_text())
    finals, log = {}, []
    for r in runs:
        d = out / r["name"]
        data = root / r["data"]
        extra = [x for x in r.get("extra", []) if (data / x).exists()]
        if len(extra) < len(r.get("extra", [])):
            print(f"skip {r['name']}: missing {r['extra']}", flush=True)
            continue
        t = time.time()
        bb = a.backbone
        if r.get("backbone"):
            from huggingface_hub import snapshot_download
            bb = snapshot_download(r["backbone"], local_dir=str(out / "_bb" / r["backbone"].split("/")[-1]),
                                   allow_patterns=["config.json", "*.bin", "*.safetensors"])
        cmd = [sys.executable, str(HERE / "train.py"), "--data", str(data), "--backbone", bb, "--out", str(d),
               "--device", a.device, "--epochs", str(r.get("epochs", 3)), "--seed", str(r["seed"]),
               "--val-file", "calib_dev.jsonl", "--token-budget", str(a.token_budget)]
        if extra:
            cmd += ["--extra-train", *extra]
        if r.get("lr_encoder"):
            cmd += ["--lr-encoder", str(r["lr_encoder"])]
        print("$", " ".join(cmd), flush=True)
        subprocess.run(cmd, check=True)
        cks = sorted(d.glob("ckpt_*.pt"), key=lambda p: int(p.stem.split("_")[1]))
        for p in cks[:-1]:
            p.unlink()
        finals[r["name"]] = cks[-1]
        log.append({**r, "ckpt": str(cks[-1]), "seconds": round(time.time() - t)})
        (out / "runs.json").write_text(json.dumps(log, indent=1))
    same = {r["name"] for r in log if not r.get("backbone")}
    ingredients = [str(p) for n, p in finals.items() if n in same] + ([a.baseline] if a.baseline else [])
    subprocess.run([sys.executable, str(HERE / "soup.py"), *ingredients, "--data", str(root / "v1"), "--out",
                    str(out / "soup"), "--device", a.device], check=True)
    cands = {**finals, "soup": out / "soup" / "soup.pt"}
    if a.baseline:
        cands["v1_baseline"] = Path(a.baseline)
    for name, ck in cands.items():
        d = out / "preds" / name
        d.mkdir(parents=True, exist_ok=True)
        for split in ("calib_dev", "calib_holdout"):
            write_preds(ck, root / "v1" / f"{split}.jsonl", d / f"{split}.jsonl", a.device)
    print("done", json.dumps({k: str(v) for k, v in cands.items()}), flush=True)


if __name__ == "__main__":
    main()
