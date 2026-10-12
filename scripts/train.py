"""Train MayaZ on a built dataset; validate on the calib split only (never test/ or eval/ — those wait for the
user's P3 gate).

Usage:
  python scripts/train.py --data data/mayaz_v1 --backbone data/raw/ettin-encoder-32m --out runs/v1 [--device cuda]
  python scripts/train.py --data DIR --backbone tiny --out DIR --max-steps 5      # CPU plumbing check
Outputs in --out: metrics.json (config + validation history), ckpt_<samples>.pt, val_predictions.jsonl,
failing_cases.json (wrong argmax or p_student(gold) < 0.5 * p_teacher(gold)), summary.json.
"""
from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

import torch

from mayaz.model.decision import MayaZ
from mayaz.model.encoder import load_encoder, tiny_config
from mayaz.model.render import TextEncoder
from mayaz.train.data import load_items, make_examples
from mayaz.train.evaluate import evaluate, failing_cases, predict
from mayaz.train.loop import TrainConfig, train


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--backbone", required=True, help="checkpoint folder, or 'tiny' for a random tiny model")
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--eval-every", type=int, default=20_000, help="validate every N training samples")
    ap.add_argument("--step-samples", type=int, default=64)
    ap.add_argument("--token-budget", type=int, default=16384)
    ap.add_argument("--limit-train", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--lr-encoder", type=float, default=None, help="encoder learning rate (default: TrainConfig's)")
    ap.add_argument("--val-file", default="calib.jsonl", help="validation file inside --data (v2: calib_dev.jsonl)")
    ap.add_argument("--extra-train", nargs="*", default=[], help="more training files inside --data (train_gen.jsonl)")
    a = ap.parse_args()
    if "holdout" in a.val_file:
        raise SystemExit("calib_holdout is for the final report only, never for validation during training")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(a.seed)
    t0 = time.time()

    tok = TextEncoder()
    train_items = load_items(Path(a.data) / "train.jsonl")[: a.limit_train]
    for extra in a.extra_train:
        if not Path(extra).name.startswith("train"):
            raise SystemExit(f"--extra-train {extra}: only train*.jsonl files")
        train_items += load_items(Path(a.data) / extra)
    val_items = load_items(Path(a.data) / a.val_file)
    train_ex, val_ex = make_examples(train_items, tok), make_examples(val_items, tok)
    print(f"train {len(train_ex)} val {len(val_ex)} rendered in {time.time() - t0:.0f}s", flush=True)

    if a.backbone == "tiny":
        model = MayaZ(tiny_config())
    else:
        enc = load_encoder(a.backbone)
        model = MayaZ(enc.cfg, encoder=enc)
    cfg = TrainConfig(epochs=a.epochs, step_samples=a.step_samples, token_budget=a.token_budget,
                      eval_every_samples=a.eval_every, seed=a.seed,
                      **({"lr_encoder": a.lr_encoder} if a.lr_encoder else {}))
    step_losses: list[float] = []
    hist = train(model, train_ex, val_ex, cfg, out, a.device, max_steps=a.max_steps,
                 log=lambda msg: print(msg, flush=True), on_step=step_losses.append)

    probs = predict(model, val_ex, a.device, fp16=cfg.fp16 and a.device.startswith("cuda"))
    with open(out / "val_predictions.jsonl", "w") as f:
        for e, p in zip(val_ex, probs, strict=True):
            f.write(json.dumps({"id": e.item["id"], "keys": e.keys, "pred": p.round(6).tolist()}) + "\n")
    fails = failing_cases(val_ex, probs)
    (out / "failing_cases.json").write_text(json.dumps(fails, ensure_ascii=False, indent=1))
    final = evaluate(val_ex, probs)

    def window(i: int) -> float:  # mean loss over steps i-4..i+5 (1-based), robust to single-step noise
        w = step_losses[max(0, i - 5): i + 5]
        return statistics.mean(w) if w else float("nan")

    (out / "step_losses.json").write_text(json.dumps(step_losses))
    summary = {"steps": len(step_losses), "samples": hist[-1]["samples"], "epochs": cfg.epochs,
               "elapsed_s": round(time.time() - t0), "device": a.device,
               "gpu": torch.cuda.get_device_name(0) if a.device.startswith("cuda") else None,
               "loss_step10": window(10), "loss_step200": window(200),
               "curve": [{"samples": h["samples"], **{k: h["val"]["overall"][k] for k in ("accuracy", "soft_ce",
                                                                                         "brier")}}
                         for h in hist if h["val"]],
               "final_val": final["overall"], "failing_cases": len(fails),
               "failing_by_reason": {r: sum(r in x["reasons"] for x in fails)
                                     for r in ("wrong_argmax", "under_confident")}}
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1), flush=True)


if __name__ == "__main__":
    main()
