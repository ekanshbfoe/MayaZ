"""M3.6: one evaluation of a checkpoint on the held-out test split and the eval sets (user-approved 2026-10-11).

Usage: python scripts/evaluate_heldout.py --ckpt CKPT --data data/mayaz_v1 --out RUN [--device cuda]
Writes RUN/heldout_metrics.json and RUN/predictions/<name>.jsonl ({id, keys, pred}). Never used for selection:
v2 candidates are chosen on calib-dev and compared on calib-holdout only.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from mayaz.eval.heldout import as_item, permutation_flips, position_report, predict_items
from mayaz.model.decision import HeadConfig, MayaZ
from mayaz.model.encoder import EncoderConfig
from mayaz.model.render import TextEncoder
from mayaz.train.data import load_items, make_examples
from mayaz.train.evaluate import evaluate


def load(ckpt: str, device: str) -> MayaZ:
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    m = MayaZ(EncoderConfig(**ck["enc_cfg"]), HeadConfig(**ck["head_cfg"]))
    m.load_state_dict(ck["model"])
    return m.to(device).eval()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--token-budget", type=int, default=32768)
    ap.add_argument("--only", nargs="*", help="subset of file names, e.g. test typed_decisions")
    a = ap.parse_args()
    out = Path(a.out)
    (out / "predictions").mkdir(parents=True, exist_ok=True)
    model = load(a.ckpt, a.device)
    fp16 = a.device.startswith("cuda")
    kw = {"device": a.device, "token_budget": a.token_budget, "fp16": fp16}
    files = {"test": Path(a.data) / "test.jsonl",
             **{p.stem: p for p in sorted((Path(a.data) / "eval").glob("*.jsonl"))}}
    if a.only:
        files = {k: v for k, v in files.items() if k in a.only}
    tok = TextEncoder()
    res = {}
    for name, path in files.items():
        t0 = time.time()
        items = [as_item(r) for r in load_items(path)]
        probs = predict_items(model, items, **kw)
        small = [i for i, it in enumerate(items) if len(it["options"]) <= 64]
        ex = make_examples([items[i] for i in small], tok)
        r = {"metrics": evaluate(ex, [probs[i] for i in small]),
             "accuracy_all": float(np.mean([it["options"][int(np.argmax(p))]["key"] == it["gold"]
                                            for it, p in zip(items, probs, strict=True)])),
             "n": len(items), "n_tournament": len(items) - len(small),
             "position": position_report(items, probs)}
        if name == "test":
            hn = [i for i, e in enumerate(ex) if e.item.get("hard_negatives")]
            bal = [i for i in range(len(ex)) if i not in set(hn)]
            for tag, idx in (("hard_negative", hn), ("balanced", bal)):
                if idx:
                    r[tag] = evaluate([ex[i] for i in idx], [probs[small[i]] for i in idx])["overall"]
            r["permutation"] = permutation_flips(model, items, probs, **kw)
        r["seconds"] = round(time.time() - t0, 1)
        res[name] = r
        with open(out / "predictions" / f"{name}.jsonl", "w") as f:
            for it, p in zip(items, probs, strict=True):
                f.write(json.dumps({"id": it["id"], "keys": [o["key"] for o in it["options"]],
                                    "pred": np.round(p, 6).tolist()}) + "\n")
        print(f"{name:18s} n={r['n']:5d} acc={r['accuracy_all']:.4f} spread={r['position']['spread']:.3f} "
              f"{r['seconds']}s", flush=True)
        (out / "heldout_metrics.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
