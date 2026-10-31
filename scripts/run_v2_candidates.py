"""V2 Phase B (Kaggle GPU): train a generation of 17M candidates, each from Step 0, and package them for the gates.

Usage: python scripts/run_v2_candidates.py --data DATA --backbone ETTIN_DIR --cands CANDS.json --out OUT
           [--device cuda] [--smoke] [--gen-file generation.json]
CANDS.json: [{"cid": "g1c1", "seed": 0, "train": {TrainConfig overrides, e.g. "la_tau": 1.0},
              "render": {RenderConfig overrides, e.g. "tail_frac": 0.25}, "note": "hypothesis"}]
Step 0 (doc/rules/v2.md §3): every candidate builds a fresh MayaZ from the pretrained Ettin backbone folder; no
MayaZ checkpoint is ever loaded. Selection data: DATA/calib_dev.jsonl only.
Per candidate, in OUT/cands/<cid>/:
  mayaz-17m/{mayaz_fp32.onnx, tokenizer.json, temperatures.json, render.json}   the release the gates score
  ckpt.pt, train_summary.json (config, calib-dev metrics, parity, timings)       archived on PASS or FAIL
Gates per candidate: ONNX fp32 vs torch on 200 calib-dev items, argmax agreement 100% and max |dlogit| < 1e-3
(else the candidate is marked export_failed and gets no release folder). --smoke: 30 steps on 2,000 items for the
first candidate only (pipeline check before spending the generation's GPU time). --gen-file names the summary list
written to OUT (one file per worker when several processes share OUT, one GPU each).
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import shutil
import time
import traceback
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from mayaz.data.sources import MANDATE_32M_ALLOW, check_trainable
from mayaz.eval.calibration import fit_temperatures
from mayaz.export.onnx import export_onnx
from mayaz.model.decision import MayaZ
from mayaz.model.encoder import load_encoder, tiny_config
from mayaz.model.render import TOKENIZER_PATH, RenderConfig, TextEncoder, collate, render_item
from mayaz.runtime import Session
from mayaz.train.aux import template_priors
from mayaz.train.data import load_items, make_examples
from mayaz.train.evaluate import evaluate, predict
from mayaz.train.loop import TrainConfig, save_checkpoint, train
from mayaz.train.probe import probe_metrics, trace_blocks

TIER = os.environ.get("MAYAZ_TIER", "mayaz-17m")  # the release folder name, e.g. mayaz-32m (32M roadmap)
# 32M roadmap Phase 0.1: "q_chunk,l_max" exports the chunked-attention graph (equal logits, no [L, L] tensor)
EXPORT_CHUNK = tuple(int(x) for x in os.environ["MAYAZ_EXPORT_CHUNK"].split(",")) \
    if os.environ.get("MAYAZ_EXPORT_CHUNK") else None
PARITY_N = 200


def build_model(c: dict, backbone: str):
    """Step 0: the pretrained Ettin backbone (or the tiny test config) with a fresh head.
    "head_seed" (optional) fixes the head's random init independently of "seed" (data order, dropout), so seeds of
    one recipe share a head basin and can be weight-averaged (greedy soup; R6, Fable audit). Without "head_seed"
    the init is exactly the legacy one (torch seeded with "seed")."""
    seed = c.get("seed", 0)
    torch.manual_seed(c.get("head_seed", seed))
    model = MayaZ(tiny_config()) if backbone == "tiny" else MayaZ((enc := load_encoder(backbone)).cfg, encoder=enc)
    if "head_seed" in c:
        torch.manual_seed(seed)  # dropout and other training randomness follow the data seed
    return model


ITEM_CAPS = {"mayaz-17m": 50_000, "mayaz-32m": 100_000, "mayaz-68m": 170_000}  # doc/rules/v2.md §1
ITEM_CAP = ITEM_CAPS[TIER]


def mandate_allow() -> frozenset:
    """Sources the tier's mandate admits despite their licence (the 32M mandate, engineer 2026-10-30: ANLI, MNLI;
    its files are releasable: false); every other tier trains on permissive sources only."""
    return MANDATE_32M_ALLOW if TIER == "mayaz-32m" else frozenset()


def item_cap(c: dict) -> int:
    """The tier's item cap for one candidate: ITEM_CAP unless the candidate carries a dated engineer override
    ("cap_override": {"max_items", "decided", "by": "engineer"}; g14, 2026-10-19)."""
    o = c.get("cap_override")
    if not o:
        return ITEM_CAP
    if o.get("by") != "engineer" or not o.get("decided") or int(o.get("max_items", 0)) <= ITEM_CAP:
        raise ValueError(f"{c.get('cid')}: cap_override needs max_items > {ITEM_CAP}, decided and by: engineer")
    return int(o["max_items"])


class EpochTrace:
    """Per-epoch training trace, recorded only (mayaz.train.probe; Fable post-g17 section 4; candidate key "trace":
    {"blocks": ["paws", "injection", "applies"], "calib_dev": true}). Nothing is held out and the weights are never
    changed: the shipped epoch is always the last."""

    def __init__(self, blocks: dict[str, tuple[list[dict], list]], dev, device: str, fp16: bool, log=print):
        self.blocks, self.dev, self.device, self.fp16, self.log = blocks, dev, device, fp16, log
        self.trace: list[dict] = []

    def __call__(self, epoch: int, model) -> None:
        row: dict = {"epoch": epoch}
        for b, (its, ex) in self.blocks.items():
            probs = predict(model, ex, self.device, fp16=self.fp16)
            row[b] = {"accuracy": evaluate(ex, probs)["overall"]["accuracy"], "n": len(ex)}
            if b == "injection":
                row[b].update({k: v for k, v in probe_metrics(its, probs).items() if k != "n"})
        if self.dev:
            v = evaluate(self.dev, predict(model, self.dev, self.device, fp16=self.fp16))
            row["calib_dev"] = {"accuracy": v["overall"]["accuracy"],
                                "by_type": {t: r["accuracy"] for t, r in v["by_type"].items()}}
        self.trace.append(row)
        self.log(f"[trace] epoch={epoch} " + " ".join(f"{k}={r['accuracy']:.4f}" for k, r in row.items()
                                                       if isinstance(r, dict)))

    def finish(self) -> dict:
        return {"blocks": sorted(self.blocks), "calib_dev": self.dev is not None, "trace": self.trace}


def run_one(c: dict, train_items: list[dict], dev_items: list[dict], backbone: str, out: Path, device: str,
            smoke: bool) -> dict:
    cid = c["cid"]
    d = out / "cands" / cid
    d.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    rcfg = RenderConfig.from_dict(c.get("render"))
    tcfg = TrainConfig(**{"eval_every_samples": 10**9, "seed": c.get("seed", 0), **c.get("train", {})})
    tok = TextEncoder()
    if c.get("train_file"):  # a data variant inside --data (same cap, same overlap checks)
        train_items = load_items(Path(c["data_dir"]) / c["train_file"])
        if len(train_items) > item_cap(c):
            raise ValueError(f"{c['train_file']}: {len(train_items)} items exceed the {TIER} cap ({item_cap(c)})")
    check_trainable(train_items, allow=mandate_allow())  # P10: every training path, not only the builder
    fp16 = tcfg.fp16 and device.startswith("cuda")
    log = lambda m: print(f"[{cid}] {m}", flush=True)  # noqa: E731
    if c.get("probe"):  # Fable post-g17 G17-1: the held-out probe and the rollback rule are abandoned
        raise ValueError(f"{cid}: the \"probe\" key (held-out probe, rollback) was abandoned after g17; use \"trace\"")
    items = train_items[:2000] if smoke else train_items
    priors = template_priors(items) if tcfg.la_tau else None
    tr, dev = make_examples(items, tok, rcfg, priors), make_examples(dev_items, tok, rcfg)
    trace = None
    if c.get("trace"):  # per-epoch fit trace on the training file's own blocks and calib-dev, recorded only
        if tcfg.ema_frac:
            raise ValueError(f"{cid}: the trace reads raw weights; it cannot be combined with EMA")
        t = c["trace"]
        blocks = trace_blocks(train_items, t.get("blocks", ["paws", "injection", "applies"]), 64 if smoke else None)
        trace = EpochTrace({b: (v, make_examples(v, tok, rcfg)) for b, v in blocks.items()},
                           (dev[:64] if smoke else dev) if t.get("calib_dev", True) else None, device, fp16, log)
    model = build_model(c, backbone)  # Step 0: pretrained Ettin (or tiny for local checks), fresh head
    hist = train(model, tr, [], tcfg, None, device, max_steps=30 if smoke else None, log=log, on_epoch=trace)
    probs = predict(model, dev, device, fp16=fp16)
    val = evaluate(dev, probs)
    save_checkpoint(model, d / "ckpt.pt", render=rcfg.to_dict(), cand=c)
    t_train = time.time() - t0

    rel = d / TIER
    rel.mkdir(exist_ok=True)
    sample = next(it for it in dev_items if len(it["options"]) >= 3)
    model = model.cpu().float().eval()
    export_onnx(model, rel / "mayaz_fp32.onnx", sample, chunk=EXPORT_CHUNK)
    sess = Session(rel / "mayaz_fp32.onnx", threads=2)
    agree, dmax = 0, 0.0
    with torch.no_grad():
        for it in dev_items[:PARITY_N]:
            b = collate([render_item(it, tok, rcfg)])
            zo = sess.logits(b)[0]
            zt = model(**{k: torch.from_numpy(v) for k, v in b.items()})[0].numpy()
            agree += int(zo.argmax() == zt.argmax())
            dmax = max(dmax, float(np.abs(zo - zt).max()))
    parity = {"n": PARITY_N, "argmax_agreement": agree / PARITY_N, "max_abs_dlogit": dmax}
    ok = agree == PARITY_N and dmax < 1e-3
    if ok:
        z = [sess.logits(collate([render_item(it, tok, rcfg)]))[0] for it in dev_items]
        gold = [[o["key"] for o in it["options"]].index(it["gold"]) for it in dev_items]
        temps = fit_temperatures([it["type"] for it in dev_items], z, gold)
        temps["fitted_on"] = {"model": "mayaz_fp32.onnx", "items": "calib_dev.jsonl", "n": len(dev_items)}
        (rel / "temperatures.json").write_text(json.dumps(temps, indent=1))
        (rel / "render.json").write_text(json.dumps(rcfg.to_dict(), indent=1))
        shutil.copy(TOKENIZER_PATH, rel / "tokenizer.json")
    else:
        shutil.rmtree(rel)
    summary = {"cid": cid, "cand": c, "train_config": asdict(tcfg), "render": rcfg.to_dict(), "smoke": smoke,
               "train_items": len(tr), "templates_with_prior": len(priors or {}), "steps": hist[-1]["step"],
               "samples": hist[-1]["samples"], "calib_dev": val["overall"],
               "calib_dev_by_type": val.get("by_type"), "parity": parity,
               "trace": trace.finish() if trace is not None else None,
               "status": "ok" if ok else "export_failed", "train_s": round(t_train), "total_s": round(time.time() - t0)}
    (d / "train_summary.json").write_text(json.dumps(summary, indent=1, default=float))
    del model, sess
    gc.collect()
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--backbone", required=True)
    ap.add_argument("--cands", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--gen-file", default="generation.json")
    a = ap.parse_args()
    data, out = Path(a.data), Path(a.out)
    cands = json.loads(Path(a.cands).read_text())
    # the default train.jsonl is only needed (and only staged) when a candidate has no train_file of its own
    train_items = load_items(data / "train.jsonl") if any(not c.get("train_file") for c in cands) else []
    dev_items = load_items(data / "calib_dev.jsonl")
    if len(train_items) > ITEM_CAP:
        raise SystemExit(f"{len(train_items)} train items exceed the {TIER} cap (doc/rules/v2.md §1)")
    results = []
    for c in cands[:1] if a.smoke else cands:
        c = {**c, "data_dir": str(data)}
        try:
            r = run_one(c, train_items, dev_items, a.backbone, out, a.device, a.smoke)
        except Exception as e:  # one broken candidate must not take the generation down
            traceback.print_exc()
            r = {"cid": c["cid"], "cand": c, "status": "crashed", "error": f"{type(e).__name__}: {e}"}
            (out / "cands" / c["cid"]).mkdir(parents=True, exist_ok=True)
            (out / "cands" / c["cid"] / "train_summary.json").write_text(json.dumps(r, indent=1))
        results.append(r)
        print(json.dumps({k: r.get(k) for k in ("cid", "status", "calib_dev", "parity", "total_s")}, default=float),
              flush=True)
    (out / a.gen_file).write_text(json.dumps(results, indent=1, default=float))
    if a.smoke and results[0]["status"] != "ok":
        raise SystemExit("smoke candidate failed")


if __name__ == "__main__":
    main()
