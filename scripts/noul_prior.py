"""Post-hoc noul prior shift (rev. 2 roadmap 0.9, Fable R20): one threshold beta on z(true) - z(false), fitted on the
proxy dev set's half A and reported once on half B.

Usage: python scripts/noul_prior.py --release DIR[,DIR...] --proxy data/proxy_dev --out runs/noul_prior
           [--max-temp 65]
Prediction with the shift: "true" iff z_true - z_false > beta (beta = 0 is the shipped argmax). Objective on A:
balanced accuracy over the pooled releases (one beta for all, as a soup would ship one); grid -4..4, step 0.05, ties
go to the beta closest to 0. Proxy A's gold is about 77% "true", so plain accuracy would reward the yes prior that
the shift is meant to remove. B is read once, after the fit: accuracy, balanced accuracy and the paired item gain
(beta vs 0) with a 95% bootstrap CI. Logits per release are cached in OUT/logits_<name>.json.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from mayaz.model.render import RenderConfig, TextEncoder, collate, render_item
from mayaz.runtime import Session

sys.path.insert(0, str(Path(__file__).resolve().parent))
from proxy_eval import _cool  # noqa: E402

GRID = np.round(np.arange(-4.0, 4.0001, 0.05), 2)


def _predict(delta: np.ndarray, beta: float) -> np.ndarray:
    return (delta > beta).astype(int)  # 1 = "true"


def balanced_accuracy(gold: np.ndarray, pred: np.ndarray) -> float:
    return float(np.mean([np.mean(pred[gold == c] == c) for c in (0, 1) if np.any(gold == c)]))


def fit_beta(delta: np.ndarray, gold: np.ndarray, grid: np.ndarray = GRID) -> float:
    scores = np.array([balanced_accuracy(gold, _predict(delta, b)) for b in grid])
    best = np.flatnonzero(scores >= scores.max() - 1e-12)
    return float(grid[best[np.argmin(np.abs(grid[best]))]])


def paired_gain(gold: np.ndarray, base: np.ndarray, new: np.ndarray, n_boot: int = 10000, seed: int = 0) -> dict:
    d = (new == gold).astype(float) - (base == gold).astype(float)
    rng = np.random.default_rng(seed)
    boots = d[rng.integers(0, len(d), (n_boot, len(d)))].mean(1)
    return {"items": int(d.sum()), "mean": float(d.mean()), "ci95": [float(np.quantile(boots, .025)),
                                                                      float(np.quantile(boots, .975))]}


def logits(release: Path, items: list[dict], max_temp: float) -> dict:
    tok = TextEncoder(release / "tokenizer.json")
    rj = release / "render.json"
    cfg = RenderConfig.from_dict(json.loads(rj.read_text())) if rj.exists() else RenderConfig()
    sess = Session(release / "mayaz_fp32.onnx", threads=1)
    out = {}
    for it in items:
        _cool(max_temp)
        z = sess.logits(collate([render_item(it, tok, cfg)], tok.pad_id))[0][: len(it["options"])]
        k = [o["key"] for o in it["options"]]
        out[it["id"]] = float(z[k.index("true")] - z[k.index("false")])
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--release", required=True)
    ap.add_argument("--proxy", default="data/proxy_dev")
    ap.add_argument("--out", default="runs/noul_prior")
    ap.add_argument("--max-temp", type=float, default=65.0)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    halves = {h: [it for it in map(json.loads, open(Path(a.proxy) / f"proxy_dev_{h}.jsonl")) if it["type"] == "noul"]
              for h in ("A", "B")}
    deltas = {}
    for rel in map(Path, a.release.split(",")):
        name = rel.parent.name if rel.name.startswith("mayaz-") else rel.name
        cache = out / f"logits_{name}.json"
        if not cache.exists():
            cache.write_text(json.dumps(logits(rel, halves["A"] + halves["B"], a.max_temp)))
        deltas[name] = json.loads(cache.read_text())

    def stack(h):
        g = np.array([int(it["gold"] == "true") for it in halves[h]])
        return np.concatenate([[d[it["id"]] for it in halves[h]] for d in deltas.values()]), np.tile(g, len(deltas))

    da, ga = stack("A")
    beta = fit_beta(da, ga)
    db, gb = stack("B")  # read once, after the fit
    res = {"beta": beta, "objective": "balanced accuracy on proxy A noul, pooled over releases",
           "releases": list(deltas), "n_A": len(halves["A"]), "n_B": len(halves["B"]),
           "A": {"bal_acc_0": balanced_accuracy(ga, _predict(da, 0)),
                 "bal_acc_beta": balanced_accuracy(ga, _predict(da, beta))},
           "B": {"acc_0": float(np.mean(_predict(db, 0) == gb)), "acc_beta": float(np.mean(_predict(db, beta) == gb)),
                 "bal_acc_0": balanced_accuracy(gb, _predict(db, 0)),
                 "bal_acc_beta": balanced_accuracy(gb, _predict(db, beta)),
                 "yes_rate_0": float(np.mean(_predict(db, 0))), "yes_rate_beta": float(np.mean(_predict(db, beta))),
                 "gold_yes_rate": float(np.mean(gb)),
                 "paired_gain_per_release": paired_gain(gb, _predict(db, 0), _predict(db, beta))}}
    res["B"]["paired_gain_per_release"]["items"] = res["B"]["paired_gain_per_release"]["items"] / len(deltas)
    (out / "noul_prior.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
