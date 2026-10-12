"""Family K1 (Kaggle): the 68M teacher's signal on every v1 training item.

Usage: python scripts/teacher_logits.py --data ROOT/v1 --teacher ckpt.pt --backbone BACKBONE --out OUT [--device cuda]
  T-in: the frozen teacher (F68_v1) on all of train.jsonl (it trained on these items: in-sample).
  T-cf: two teachers of the same recipe, each trained on one group-hash half (assign_fold(group, 2)), each
        predicting the other half, so every item gets a prediction from a model that never saw it.
Outputs: OUT/teacher_logits_in.jsonl, OUT/teacher_logits_cf.jsonl ({id, keys, logits}; logits are log-softmax,
which equal the raw logits up to a per-item constant, so softmax(logits / τ) is unchanged), OUT/summary.json.
Validation during training is calib_dev only.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from mayaz.data.split import assign_fold
from mayaz.model.decision import HeadConfig, MayaZ
from mayaz.model.encoder import EncoderConfig, load_encoder, tiny_config
from mayaz.model.render import TextEncoder
from mayaz.train.data import load_items, make_examples
from mayaz.train.evaluate import evaluate, predict
from mayaz.train.loop import TrainConfig, train


def write_logits(path: Path, examples, probs) -> None:
    with open(path, "a") as f:
        for e, p in zip(examples, probs, strict=True):
            z = np.log(np.maximum(p, 1e-30))
            f.write(json.dumps({"id": e.item["id"], "keys": e.keys, "logits": z.round(5).tolist()}) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--teacher", required=True)
    ap.add_argument("--backbone", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--token-budget", type=int, default=16384)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    out, data = Path(a.out), Path(a.data)
    out.mkdir(parents=True, exist_ok=True)
    for name in ("teacher_logits_in.jsonl", "teacher_logits_cf.jsonl"):
        (out / name).unlink(missing_ok=True)
    t0 = time.time()
    tok = TextEncoder()
    train_ex = make_examples(load_items(data / "train.jsonl"), tok)
    dev_ex = make_examples(load_items(data / "calib_dev.jsonl"), tok)
    fp16 = a.device.startswith("cuda")
    summary = {"train": len(train_ex)}

    ck = torch.load(a.teacher, map_location="cpu", weights_only=False)
    teacher = MayaZ(EncoderConfig(**ck["enc_cfg"]), HeadConfig(**ck["head_cfg"]))
    teacher.load_state_dict(ck["model"])
    teacher.to(a.device)
    probs = predict(teacher, train_ex, a.device, fp16=fp16)
    write_logits(out / "teacher_logits_in.jsonl", train_ex, probs)
    summary["in"] = {"train_acc": evaluate(train_ex, probs)["overall"]["accuracy"],
                     "calib_dev_acc": evaluate(dev_ex, predict(teacher, dev_ex, a.device, fp16=fp16))["overall"][
                         "accuracy"], "seconds": round(time.time() - t0)}
    print(json.dumps({"T-in": summary["in"]}), flush=True)
    del teacher, ck
    if fp16:
        torch.cuda.empty_cache()

    half = [assign_fold(e.item["group"], 2) for e in train_ex]
    summary["cf"] = []
    for f in (0, 1):
        torch.manual_seed(a.seed + f)
        tr = [e for e, h in zip(train_ex, half, strict=True) if h != f]
        ho = [e for e, h in zip(train_ex, half, strict=True) if h == f]
        if a.backbone == "tiny":
            model = MayaZ(tiny_config())
        else:
            enc = load_encoder(a.backbone)
            model = MayaZ(enc.cfg, encoder=enc)
        cfg = TrainConfig(epochs=a.epochs, token_budget=a.token_budget, eval_every_samples=10**12, seed=a.seed + f)
        hist = train(model, tr, dev_ex, cfg, out / f"half_{f}", a.device, max_steps=a.max_steps,
                     log=lambda m, f=f: print(f"[half {f}] {m}", flush=True))
        for p in (out / f"half_{f}").glob("ckpt_*.pt"):
            p.unlink()  # only the logits are needed; checkpoints would cost 2 x 290 MB of output
        p_ho = predict(model, ho, a.device, fp16=fp16)
        write_logits(out / "teacher_logits_cf.jsonl", ho, p_ho)
        rec = {"half": f, "train": len(tr), "heldout": len(ho),
               "heldout_acc": evaluate(ho, p_ho)["overall"]["accuracy"],
               "calib_dev_acc": hist[-1]["val"]["overall"]["accuracy"] if hist and hist[-1]["val"] else None,
               "seconds": round(time.time() - t0)}
        summary["cf"].append(rec)
        print(json.dumps(rec), flush=True)
        del model
        if fp16:
            torch.cuda.empty_cache()
    (out / "summary.json").write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
