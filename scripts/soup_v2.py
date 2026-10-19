"""V2 greedy model soup (rev. 2 roadmap Phase 6; Fable R5-R7): one checkpoint averaged from Step-0 seed runs of one
recipe, selected on the proxy dev set's half A and reported on half B.

Usage: python scripts/soup_v2.py CKPT ... --proxy data/proxy_dev --out DIR [--device cpu]
       python scripts/soup_v2.py CKPT_A CKPT_B --proxy data/proxy_dev --out DIR --barrier
Scores are the proxy selection score (mayaz.proxy.selection_score: routing, intent, ordinal, multi-hop).
Soup: ingredients ranked by their own proxy-A score; each is added only if the uniform average's proxy-A score
does not drop. Every ingredient must carry the same head_seed (runs/v2 candidates "head_seed"), else the heads are
not aligned and averaging them is destructive (R6): the script refuses. Proxy B is read once, for the report.
--barrier: score on proxy A along the straight line between two checkpoints, alpha in {0, .25, .5, .75, 1};
barrier = max over interior alpha of chord(alpha) - curve(alpha), chord = the straight line between the endpoint
scores (Fable B7: mean(endpoints) - min(interior) mostly measured the endpoints' gap), with its item SE (paired over
the selection items) and the SE-free old statistic for comparison. Gen A's soup gate: barrier < 1 pt at alpha 0.5.
Temperatures are not inherited: refit them on the soup's exported ONNX logits before release.
Outputs: soup.pt + soup.json, or barrier.json.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from mayaz.model.decision import HeadConfig, MayaZ
from mayaz.model.encoder import EncoderConfig
from mayaz.model.render import RenderConfig, TextEncoder
from mayaz.proxy import SELECTION_FAMILIES, selection_score
from mayaz.train.data import load_items, make_examples
from mayaz.train.evaluate import predict
from mayaz.train.soup import average_states

ALPHAS = (0.0, 0.25, 0.5, 0.75, 1.0)


def accuracy(model, half: tuple[list[dict], list], device: str, with_items: bool = False):
    """The proxy selection score of one half (mayaz.proxy.selection_score: routing, intent, ordinal, multi-hop);
    with_items: also the per-item correctness."""
    items, examples = half
    probs = predict(model, examples, device, fp16=device.startswith("cuda"))
    correct = {it["id"]: int(int(np.argmax(p)) == e.gold) for it, e, p in zip(items, examples, probs, strict=True)}
    score = selection_score(items, correct)["score"]
    return (score, correct) if with_items else score


def chord_barrier(items: list[dict], curve: list[dict], correct: list[dict]) -> dict:
    """Fable B7: the largest drop of the interpolation curve below the chord between its endpoints, and the paired
    item SE of that drop (selection families are all accuracy-scored, so the score is the item mean)."""
    sel = [it["id"] for it in items if it["meta"]["family"] in SELECTION_FAMILIES]
    c = np.array([[cr[i] for i in sel] for cr in correct], dtype=float)
    best = None
    for j in range(1, len(curve) - 1):
        al = curve[j]["alpha"]
        d = (1 - al) * c[0] + al * c[-1] - c[j]
        drop = (1 - al) * curve[0]["proxy_A"] + al * curve[-1]["proxy_A"] - curve[j]["proxy_A"]
        if best is None or drop > best["barrier"]:
            best = {"barrier": float(drop), "alpha": al, "se": float(d.std(ddof=1) / np.sqrt(len(sel)))}
    return {**best, "n_items": len(sel)}


def lerp(a: dict, b: dict, alpha: float) -> dict:
    return {k: ((1 - alpha) * a[k].float() + alpha * b[k].float()).to(a[k].dtype) if a[k].is_floating_point()
            else a[k] for k in a}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpts", nargs="+")
    ap.add_argument("--proxy", default="data/proxy_dev")
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--barrier", action="store_true")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cks = [torch.load(p, map_location="cpu", weights_only=False) for p in a.ckpts]
    rcfg = RenderConfig.from_dict(cks[0].get("render"))
    tok = TextEncoder()
    items_a = load_items(Path(a.proxy) / "proxy_dev_A.jsonl")
    half_a = (items_a, make_examples(items_a, tok, rcfg))
    model = MayaZ(EncoderConfig(**cks[0]["enc_cfg"]), HeadConfig(**cks[0]["head_cfg"])).to(a.device)

    def score(state, examples=half_a):
        model.load_state_dict(state)
        return accuracy(model, examples, a.device)

    if a.barrier:
        if len(cks) != 2:
            raise SystemExit("--barrier takes exactly two checkpoints")
        curve, correct = [], []
        for al in ALPHAS:
            model.load_state_dict(lerp(cks[0]["model"], cks[1]["model"], al))
            sc, cr = accuracy(model, half_a, a.device, with_items=True)
            curve.append({"alpha": al, "proxy_A": sc})
            correct.append(cr)
        ends = (curve[0]["proxy_A"] + curve[-1]["proxy_A"]) / 2
        cb = chord_barrier(items_a, curve, correct)
        res = {"ckpts": a.ckpts, "head_seeds": [c.get("cand", {}).get("head_seed") for c in cks], "curve": curve,
               "barrier": cb["barrier"], "barrier_alpha": cb["alpha"], "barrier_se": cb["se"],
               "barrier_n_items": cb["n_items"], "barrier_rule": "max chord - curve (Fable B7)",
               "barrier_endpoint_mean_minus_min": ends - min(p["proxy_A"] for p in curve[1:-1]),
               "selection": "proxy half A"}
        (out / "barrier.json").write_text(json.dumps(res, indent=1))
        print(json.dumps(res, indent=1))
        return

    seeds = {c.get("cand", {}).get("head_seed") for c in cks}
    if None in seeds or len(seeds) != 1:
        raise SystemExit(f"ingredients must share one head_seed (got {sorted(map(str, seeds))}): unaligned heads "
                         "cannot be averaged (Fable R6)")
    solo = sorted(((score(c["model"]), p, c) for p, c in zip(a.ckpts, cks, strict=True)), key=lambda x: -x[0])
    kept, best = [solo[0]], solo[0][0]
    for acc, path, ck in solo[1:]:
        cand = score(average_states([c["model"] for _, _, c in kept] + [ck["model"]]))
        print(f"{path}: solo {acc:.4f}, soup with it {cand:.4f} (best {best:.4f})", flush=True)
        if cand >= best:
            kept.append((acc, path, ck))
            best = cand
    state = average_states([c["model"] for _, _, c in kept])
    items_b = load_items(Path(a.proxy) / "proxy_dev_B.jsonl")
    half_b = (items_b, make_examples(items_b, tok, rcfg))
    report_b = score(state, half_b)  # read once, after selection
    torch.save({"model": state, "enc_cfg": cks[0]["enc_cfg"], "head_cfg": cks[0]["head_cfg"],
                "render": cks[0].get("render"), "cand": cks[0].get("cand"),
                "soup": [p for _, p, _ in kept]}, out / "soup.pt")
    summary = {"selection": "proxy half A", "head_seed": seeds.pop(),
               "ingredients": [{"ckpt": p, "proxy_A": acc} for acc, p, _ in solo], "kept": [p for _, p, _ in kept],
               "soup_proxy_A": best, "soup_proxy_B": report_b,
               "note": "refit temperatures on the soup's exported ONNX logits before release"}
    (out / "soup.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
