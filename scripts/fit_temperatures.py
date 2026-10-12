"""M3.5: fit temperatures per (type x bucket) on the served INT8 logits of calib-dev; report ECE on calib-holdout.

Usage: python scripts/fit_temperatures.py --model artifacts/onnx/mayaz_int8.onnx \
           --out server/artifacts/temperatures-mayaz-32m.json
Writes the temperatures and <out stem>_report.json (ECE / accuracy / NLL per bucket, before and after, both halves).
The test split is not used here.
"""
from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from mayaz.eval.calibration import fit_temperatures
from mayaz.eval.metrics import BUCKETS
from mayaz.model.render import TextEncoder, collate, render_item
from mayaz.runtime import Session, bucket, softmax, temperature_for
from mayaz.train.data import load_items


def logits_of(sess: Session, items: list[dict]) -> list[np.ndarray]:
    tok = TextEncoder()
    return [sess.logits(collate([render_item(it, tok)]))[0] for it in items]


def ece(conf: np.ndarray, corr: np.ndarray, n_bins: int = 10) -> float:
    bins = np.minimum((conf * n_bins).astype(int), n_bins - 1)
    return float(sum((bins == b).mean() * abs(conf[bins == b].mean() - corr[bins == b].mean())
                     for b in range(n_bins) if (bins == b).any()))


def report(items, logits, temps) -> dict:
    by = defaultdict(list)
    for i, z in enumerate(logits):
        by[bucket(len(z))].append(i)
    by["all"] = list(range(len(logits)))
    out = {}
    for b in [*BUCKETS, "all"]:
        if not by[b]:
            continue
        row = {"n": len(by[b])}
        for tag, use in (("raw", False), ("cal", True)):
            ps = [softmax(logits[i], temperature_for(temps, items[i]["type"], len(logits[i])) if use else 1.0)
                  for i in by[b]]
            gold = [[o["key"] for o in items[i]["options"]].index(items[i]["gold"]) for i in by[b]]
            conf = np.array([p.max() for p in ps])
            corr = np.array([int(p.argmax()) == g for p, g in zip(ps, gold, strict=True)], float)
            row[f"ece_{tag}"] = round(ece(conf, corr), 4)
            row[f"nll_{tag}"] = round(float(np.mean([-np.log(max(p[g], 1e-12)) for p, g in zip(ps, gold,
                                                                                               strict=True)])), 4)
            row["accuracy"] = round(float(corr.mean()), 4)
        out[b] = row
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--fit", default="data/mayaz_v1/calib_dev.jsonl")
    ap.add_argument("--check", default="data/mayaz_v1/calib_holdout.jsonl")
    ap.add_argument("--out", default="server/artifacts/temperatures-mayaz-32m.json")
    ap.add_argument("--min-n", type=int, default=50)
    a = ap.parse_args()
    sess = Session(a.model, threads=2)
    t0 = time.time()
    fit_items, check_items = load_items(a.fit), load_items(a.check)
    zf, zc = logits_of(sess, fit_items), logits_of(sess, check_items)
    golds = [[o["key"] for o in it["options"]].index(it["gold"]) for it in fit_items]
    temps = fit_temperatures([it["type"] for it in fit_items], zf, golds, min_n=a.min_n)
    temps["fitted_on"] = {"model": Path(a.model).name, "items": a.fit, "n": len(fit_items)}
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(temps, indent=1))
    rep = {"temperatures": temps, "calib_dev": report(fit_items, zf, temps),
           "calib_holdout": report(check_items, zc, temps), "seconds": round(time.time() - t0, 1)}
    (out.parent / f"{out.stem}_report.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps({k: rep[k] for k in ("calib_holdout", "seconds")}, indent=1))
    print("by_key", temps["by_key"], "by_bucket", temps["by_bucket"], "global", temps["global"])


if __name__ == "__main__":
    main()
