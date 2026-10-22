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
import shutil
import time
import traceback
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from mayaz.data.sources import check_trainable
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
from mayaz.train.probe import RULES, probe_metrics, rollback_choice, split_probe

TIER = "mayaz-17m"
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


ITEM_CAP = 50_000  # doc/rules/v2.md §1


def item_cap(c: dict) -> int:
    """The 17M item cap for one candidate: ITEM_CAP unless the candidate carries a dated engineer override
    ("cap_override": {"max_items", "decided", "by": "engineer"}; g14, 2026-10-19)."""
    o = c.get("cap_override")
    if not o:
        return ITEM_CAP
    if o.get("by") != "engineer" or not o.get("decided") or int(o.get("max_items", 0)) <= ITEM_CAP:
        raise ValueError(f"{c.get('cid')}: cap_override needs max_items > {ITEM_CAP}, decided and by: engineer")
    return int(o["max_items"])


class InjectionProbe:
    """Per-epoch injection probe on held-out training-pool items and the optional rollback rule (mayaz.train.probe;
    candidate key "probe": {"frac": 0.1, "rule": "none" | "rollback", "drop": 0.10}). With "rollback" the best-probe
    epoch's weights are kept on the CPU and restored after training if the rule says so."""

    def __init__(self, spec: dict, probe_items: list[dict], examples, device: str, fp16: bool, log=print):
        self.rule, self.drop = spec.get("rule", "none"), float(spec.get("drop", 0.10))
        if self.rule not in RULES:
            raise ValueError(f"probe rule {self.rule!r}; expected one of {RULES}")
        self.items, self.ex, self.device, self.fp16, self.log = probe_items, examples, device, fp16, log
        self.trace: list[dict] = []
        self.best: tuple[float, dict] | None = None

    def __call__(self, epoch: int, model) -> None:
        if not self.ex:
            return
        m = probe_metrics(self.items, predict(model, self.ex, self.device, fp16=self.fp16))
        self.trace.append({"epoch": epoch, **m})
        self.log(f"[probe] epoch={epoch} " + " ".join(f"{k}={v:.4f}" for k, v in m.items() if k != "n"))
        r = m["recall_at_95_benign"]
        if self.rule == "rollback" and r == r and (self.best is None or r >= self.best[0]):
            self.best = (r, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()})

    def finish(self, model) -> dict:
        out = {"rule": self.rule, "trace": self.trace}
        if self.rule == "rollback":
            choice = rollback_choice(self.trace, self.drop)
            if choice["rolled_back"] and self.best is not None:
                model.load_state_dict(self.best[1])
            out.update(choice)
        self.best = None
        return out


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
            raise ValueError(f"{c['train_file']}: {len(train_items)} items exceed the 17M cap ({item_cap(c)})")
    check_trainable(train_items)  # P10: the licence gate holds for every training path, not only the builder
    fp16 = tcfg.fp16 and device.startswith("cuda")
    log = lambda m: print(f"[{cid}] {m}", flush=True)  # noqa: E731
    probe, probe_info = None, None
    if c.get("probe"):  # Fable post-g16 D1: hold the probe groups out, score them every epoch
        if tcfg.ema_frac:
            raise ValueError(f"{cid}: the probe rule reads raw weights; it cannot be combined with EMA")
        train_items, probe_items, probe_info = split_probe(train_items, float(c["probe"].get("frac", 0.10)))
        if smoke:
            probe_items = probe_items[:64]
        probe = InjectionProbe(c["probe"], probe_items, make_examples(probe_items, tok, rcfg), device, fp16, log)
    items = train_items[:2000] if smoke else train_items
    priors = template_priors(items) if tcfg.la_tau else None
    tr, dev = make_examples(items, tok, rcfg, priors), make_examples(dev_items, tok, rcfg)
    model = build_model(c, backbone)  # Step 0: pretrained Ettin (or tiny for local checks), fresh head
    hist = train(model, tr, [], tcfg, None, device, max_steps=30 if smoke else None, log=log, on_epoch=probe)
    if probe is not None:
        probe_info = {"split": probe_info, **probe.finish(model)}
    probs = predict(model, dev, device, fp16=fp16)
    val = evaluate(dev, probs)
    save_checkpoint(model, d / "ckpt.pt", render=rcfg.to_dict(), cand=c)
    t_train = time.time() - t0

    rel = d / TIER
    rel.mkdir(exist_ok=True)
    sample = next(it for it in dev_items if len(it["options"]) >= 3)
    model = model.cpu().float().eval()
    export_onnx(model, rel / "mayaz_fp32.onnx", sample)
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
               "calib_dev_by_type": val.get("by_type"), "parity": parity, "probe": probe_info,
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
        raise SystemExit(f"{len(train_items)} train items exceed the 17M cap (doc/rules/v2.md §1)")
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
