"""Greedy model soup on calib_dev (V2.7). The result is one checkpoint of the same architecture and size.

Usage: python scripts/soup.py --data data/mayaz_v2 --out runs/soup ckpt_a.pt ckpt_b.pt ... [--device cuda]
Ingredients are ranked by their own calib_dev accuracy; each is added to the soup only if the uniform average's
calib_dev accuracy does not drop. Outputs: soup.pt, soup.json (ingredient scores and the kept list),
val_predictions.jsonl (calib_dev).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from mayaz.model.decision import HeadConfig, MayaZ
from mayaz.model.encoder import EncoderConfig
from mayaz.model.render import TextEncoder
from mayaz.train.data import load_items, make_examples
from mayaz.train.evaluate import evaluate, predict
from mayaz.train.soup import average_states


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpts", nargs="+")
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    dev = make_examples(load_items(Path(a.data) / "calib_dev.jsonl"), TextEncoder())
    fp16 = a.device.startswith("cuda")
    cks = [torch.load(p, map_location="cpu", weights_only=False) for p in a.ckpts]
    model = MayaZ(EncoderConfig(**cks[0]["enc_cfg"]), HeadConfig(**cks[0]["head_cfg"])).to(a.device)
    n_params = sum(p.numel() for p in model.parameters())

    def score(state):
        model.load_state_dict(state)
        probs = predict(model, dev, a.device, fp16=fp16)
        return evaluate(dev, probs)["overall"]["accuracy"], probs

    solo = [(score(c["model"])[0], p, c) for p, c in zip(a.ckpts, cks, strict=True)]
    solo.sort(key=lambda x: -x[0])
    kept, best, best_probs = [solo[0]], *score(solo[0][2]["model"])
    for acc, path, ck in solo[1:]:
        cand, cand_probs = score(average_states([c["model"] for _, _, c in kept] + [ck["model"]]))
        print(f"{path}: solo {acc:.4f}, soup with it {cand:.4f} (best {best:.4f})", flush=True)
        if cand >= best:
            kept.append((acc, path, ck))
            best, best_probs = cand, cand_probs
    state = average_states([c["model"] for _, _, c in kept])
    model.load_state_dict(state)
    assert sum(p.numel() for p in model.parameters()) == n_params
    torch.save({"model": state, "enc_cfg": cks[0]["enc_cfg"], "head_cfg": cks[0]["head_cfg"],
                "soup": [p for _, p, _ in kept]}, out / "soup.pt")
    with open(out / "val_predictions.jsonl", "w") as f:
        for e, p in zip(dev, best_probs, strict=True):
            f.write(json.dumps({"id": e.item["id"], "keys": e.keys, "pred": p.round(6).tolist()}) + "\n")
    summary = {"ingredients": [{"ckpt": p, "calib_dev_acc": acc} for acc, p, _ in solo],
               "kept": [p for _, p, _ in kept], "soup_calib_dev_acc": best, "params": n_params}
    (out / "soup.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
