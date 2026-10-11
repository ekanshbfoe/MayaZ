"""Out-of-fold students for label cleaning (V2.2).

For each fold f (groups hashed by assign_fold), train v1's recipe from the backbone on the other folds, then
predict the held-out fold's training items and its full-option probe rows. Every item and probe is predicted by
the one model that never trained on it.

Usage:
  python scripts/train_oof.py --data DIR --backbone data/raw/ettin-encoder-32m --out runs/oof [--device cuda]
  DIR holds train.jsonl, oof_probe.jsonl (scripts/build_oof_probe.py) and calib_dev.jsonl (fold-model check).
Outputs in --out: oof_items.jsonl and oof_rows.jsonl ({id|row_id, source, fold, keys, gold, pred}),
fold_<f>/ (ckpt + metrics.json), summary.json.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from mayaz.data.split import assign_fold
from mayaz.model.decision import MayaZ
from mayaz.model.encoder import load_encoder, tiny_config
from mayaz.model.render import TextEncoder
from mayaz.train.data import load_items, make_examples
from mayaz.train.evaluate import evaluate, predict
from mayaz.train.loop import TrainConfig, train


def _write(f, e, p, fold: int, key: str) -> None:
    ident = e.item["meta"]["row_id"] if key == "row_id" else e.item["id"]
    f.write(json.dumps({key: ident, "source": e.item["source"], "fold": fold, "keys": e.keys,
                        "gold": e.item["gold"], "pred": p.round(6).tolist()}) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--backbone", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--only-fold", type=int, default=None, help="run one fold (resume a partial job)")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--step-samples", type=int, default=64)
    ap.add_argument("--token-budget", type=int, default=16384)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    out, data = Path(a.out), Path(a.data)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    tok = TextEncoder()
    train_ex = make_examples(load_items(data / "train.jsonl"), tok)
    probe_ex = make_examples(load_items(data / "oof_probe.jsonl"), tok)
    dev_ex = make_examples(load_items(data / "calib_dev.jsonl"), tok)
    print(f"train {len(train_ex)} probes {len(probe_ex)} calib_dev {len(dev_ex)} in {time.time() - t0:.0f}s",
          flush=True)
    fold_of = [assign_fold(e.item["group"], a.folds) for e in train_ex]
    probe_fold = [assign_fold(e.item["group"], a.folds) for e in probe_ex]
    fp16 = a.device.startswith("cuda")
    folds = range(a.folds) if a.only_fold is None else [a.only_fold]
    mode = "w" if a.only_fold is None else "a"
    summary = []
    with open(out / "oof_items.jsonl", mode) as fi, open(out / "oof_rows.jsonl", mode) as fr:
        for f in folds:
            torch.manual_seed(a.seed + f)
            tr = [e for e, k in zip(train_ex, fold_of, strict=True) if k != f]
            ho = [e for e, k in zip(train_ex, fold_of, strict=True) if k == f]
            hp = [e for e, k in zip(probe_ex, probe_fold, strict=True) if k == f]
            if a.backbone == "tiny":
                model = MayaZ(tiny_config())
            else:
                enc = load_encoder(a.backbone)
                model = MayaZ(enc.cfg, encoder=enc)
            cfg = TrainConfig(epochs=a.epochs, step_samples=a.step_samples, token_budget=a.token_budget,
                              eval_every_samples=10**12, seed=a.seed + f)
            hist = train(model, tr, dev_ex, cfg, out / f"fold_{f}", a.device, max_steps=a.max_steps,
                         log=lambda m, f=f: print(f"[fold {f}] {m}", flush=True))
            ho_p = predict(model, ho, a.device, fp16=fp16)
            for e, p in zip(ho, ho_p, strict=True):
                _write(fi, e, p, f, "id")
            for e, p in zip(hp, predict(model, hp, a.device, fp16=fp16), strict=True):
                _write(fr, e, p, f, "row_id")
            fi.flush()
            fr.flush()
            held = evaluate(ho, ho_p)["overall"] if ho else None
            rec = {"fold": f, "train": len(tr), "heldout": len(ho), "probes": len(hp),
                   "calib_dev": hist[-1]["val"]["overall"] if hist and hist[-1]["val"] else None,
                   "heldout_eval": held, "elapsed_s": round(time.time() - t0)}
            summary.append(rec)
            print(json.dumps(rec), flush=True)
            del model
            if fp16:
                torch.cuda.empty_cache()
    (out / "summary.json").write_text(json.dumps({"folds": summary}, indent=1))


if __name__ == "__main__":
    main()
