"""Phase 1b DeBERTa-v3-large, one cross-fitting fold on one GPU (the scheduler sets CUDA_VISIBLE_DEVICES).

Fold k trains on the external pool plus our items of every other fold, minus a salted 10% `cal` split; then it fits a
temperature per task on `cal` and writes logits for its own fold's items (out-of-fold) and for the agreement suites.
Fidelity is fixed by job.json (epochs, max_len, effective batch, lr schedule, seed 1000 + k); attempt 1 (the
scheduler's retry, e.g. after an out-of-memory) halves the per-step batch, doubles the accumulation and turns on
gradient checkpointing (recompute, no approximation), so each optimiser step is the same.
Speed only: dynamic padding to a multiple of 8, length-grouped mega-batches, fused AdamW, AMP fp16 on tensor cores,
no checkpoint written. Exit codes: 0 ok, 3 non-finite loss, 4 out of time.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import dt_lib  # noqa: E402

try:  # the kernel ships the shared modules flat next to this file; locally they live in mayaz.teachers
    from calibrate import fit_temperature
except ImportError:
    from mayaz.teachers.calibrate import fit_temperature

SALT = "mayaz-phase1b-cal-2026-10"
TASKS = ["paws", "boolq", "nli"]
N_CLASSES = [2, 2, 3]


class Teacher(nn.Module):
    def __init__(self, path: str):
        super().__init__()
        from transformers import AutoModel
        self.enc = AutoModel.from_pretrained(path).float()  # the checkpoint is stored in fp16; AMP needs fp32 masters
        h = self.enc.config.hidden_size
        self.drop = nn.Dropout(0.1)
        self.heads = nn.ModuleList([nn.Linear(h, c) for c in N_CLASSES])

    def forward(self, ids, mask, task):
        x = self.drop(self.enc(input_ids=ids, attention_mask=mask).last_hidden_state[:, 0])
        out = torch.full((len(ids), 3), -1e4, device=ids.device, dtype=x.dtype)
        for t, head in enumerate(self.heads):
            sel = task == t
            if sel.any():
                out[sel, :N_CLASSES[t]] = head(x[sel]).to(out.dtype)
        return out


def batch(tok, idx, device, pad_to=None):
    lens = tok["lens"][idx]
    L = pad_to or dt_lib.pad_len(int(lens.max()))
    ids = np.zeros((len(idx), L), np.int64)
    for j, i in enumerate(idx):
        o = tok["offsets"][i]
        ids[j, :lens[j]] = tok["ids"][o:o + lens[j]]
    ids_t = torch.from_numpy(ids)
    mask = (torch.arange(L)[None] < torch.from_numpy(lens)[:, None]).long()
    if device.type == "cuda":
        return ids_t.pin_memory().to(device, non_blocking=True), mask.pin_memory().to(device, non_blocking=True)
    return ids_t, mask


def param_groups(model: Teacher, lr: float, llrd: float, head_lr: float, wd: float = 0.01) -> list[dict]:
    n = model.enc.config.num_hidden_layers
    groups = []
    for name, p in model.named_parameters():
        if name.startswith("heads"):
            lr_p = head_lr
        elif ".layer." in name:
            lr_p = lr * llrd ** (n - 1 - int(name.split(".layer.")[1].split(".")[0]))
        else:  # embeddings and the relative-position tables: one step below the bottom layer
            lr_p = lr * llrd ** n
        groups.append({"params": [p], "lr": lr_p, "weight_decay": 0.0 if p.ndim == 1 else wd})
    return groups


def peak_gib() -> float:
    return torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else 0.0


@torch.no_grad()
def infer(model, tok, idx, device, amp, bs=128):
    order = idx[np.argsort(tok["lens"][idx], kind="stable")]
    out = {}
    for s in range(0, len(order), bs):
        b = order[s:s + bs]
        ids, mask = batch(tok, b, device)
        with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
            z = model(ids, mask, torch.from_numpy(tok["task"][b].astype(np.int64)).to(device)).float().cpu().numpy()
        for i, row in zip(b, z, strict=True):
            out[int(i)] = row
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    ap.add_argument("--job", required=True)
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--attempt", type=int, default=0)
    ap.add_argument("--deadline", type=float, default=float("inf"))
    a = ap.parse_args()
    job, work, k = json.loads(Path(a.job).read_text()), Path(a.work), a.fold
    d = job["train"]
    amp, ckpt = True, a.attempt > 0
    phys = d["phys_batch"] if not ckpt else max(1, d["phys_batch"] // 2)
    accum = d["eff_batch"] // phys
    assert phys * accum == d["eff_batch"], (phys, accum, d["eff_batch"])
    torch.manual_seed(1000 + k)
    np.random.seed(1000 + k)
    torch.set_num_threads(2)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")  # cpu: the local dry-run only
    amp = amp and device.type == "cuda"
    t0 = time.time()

    z = np.load(work / "tok/tokens.npz")
    tok = {key: z[key] for key in z.files}
    meta = [json.loads(x) for x in open(work / "tok/rows.jsonl")]
    kind = np.array([m["kind"] for m in meta])
    ids = [m["id"] for m in meta]
    is_train = (kind == "pool") | ((kind == "item") & (tok["fold"] != k))
    if job.get("smoke"):
        keep = np.array([int(dt_lib._h("smoke", i)[:4], 16) < 65536 * job["smoke_frac"] for i in ids])
        is_train &= keep
    train_all = np.flatnonzero(is_train)
    cal_ids = dt_lib.cal_split([ids[i] for i in train_all], 0.1, SALT, k)
    cal = np.array([i for i in train_all if ids[i] in cal_ids])
    fit = np.array([i for i in train_all if ids[i] not in cal_ids])
    oof = np.flatnonzero((kind == "item") & (tok["fold"] == k))
    agree = np.flatnonzero(np.char.startswith(kind.astype(str), "agree_"))
    (work / f"train_ids_{k}.txt").write_text("".join(ids[i] + "\n" for i in sorted(train_all, key=lambda i: ids[i])))

    model = Teacher(job["deberta_dir"]).to(device)
    if ckpt:
        model.enc.gradient_checkpointing_enable()
    opt = torch.optim.AdamW(param_groups(model, d["lr"], d["llrd"], d["head_lr"]),
                            fused=device.type == "cuda")
    rng = np.random.default_rng(1000 + k)
    plans = [dt_lib.grouped_batches(tok["lens"][fit], phys, rng) for _ in range(d["epochs"])]
    total = sum(math.ceil(len(p) / accum) for p in plans)
    warm = int(d["warmup"] * total)
    base = [g["lr"] for g in opt.param_groups]
    scaler = torch.amp.GradScaler(device.type, enabled=amp)
    step, nan_streak, nan_total, seen, skipped, run_loss, gnorm = 0, 0, 0, 0, 0, [], 0.0
    model.train()
    for ep, plan in enumerate(plans):
        for s in range(0, len(plan), accum):
            if time.time() > a.deadline:
                print(f"fold {k}: out of time at step {step}/{total}", flush=True)
                sys.exit(4)
            frac = step / max(1, warm) if step < warm else max(0.0, (total - step) / max(1, total - warm))
            for g, b0 in zip(opt.param_groups, base, strict=True):
                g["lr"] = b0 * frac
            micro = plan[s:s + accum]
            n_rows = sum(len(m) for m in micro)
            loss_sum = 0.0
            for m in micro:
                bi = fit[m]
                x, mask = batch(tok, bi, device)
                task = torch.from_numpy(tok["task"][bi].astype(np.int64)).to(device)
                y = torch.from_numpy(tok["label"][bi].astype(np.int64)).to(device)
                with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
                    logits = model(x, mask, task)
                loss = F.cross_entropy(logits.float(), y, reduction="sum") / n_rows
                scaler.scale(loss).backward()
                loss_sum += float(loss)
            if math.isfinite(loss_sum):
                nan_streak = 0
            else:  # under AMP the scaler skips this step and lowers its scale; fp32 has no such guard
                nan_streak += 1
                nan_total += 1
                if nan_streak > 20 or not amp:  # the scaler could not recover
                    print(f"fold {k}: non-finite loss ({nan_total} steps)", flush=True)
                    sys.exit(3)
            scaler.unscale_(opt)
            gnorm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0))
            scale = scaler.get_scale()
            scaler.step(opt)
            scaler.update()
            skipped += amp and scaler.get_scale() < scale  # inf/nan gradients: the scaler skipped this update
            run_loss.append(loss_sum)
            opt.zero_grad(set_to_none=True)
            step += 1
            seen += n_rows
            if step % 50 == 0 or step == total:
                el = time.time() - t0
                print(f"fold {k} ep {ep} step {step}/{total} loss(50) {np.mean(run_loss[-50:]):.4f} "
                      f"gnorm {gnorm:.3g} scale {scaler.get_scale() if amp else 1:.3g} skipped {skipped} "
                      f"{seen / el:.1f} rows/s mem {peak_gib():.1f} GiB", flush=True)
    t_train = time.time() - t0

    model.eval()
    z_cal = infer(model, tok, cal, device, amp)
    temps = {}
    for t, name in enumerate(TASKS):
        sel = [i for i in cal if tok["task"][i] == t]
        if sel:
            temps[name] = fit_temperature(np.stack([z_cal[i][:N_CLASSES[t]] for i in sel]), tok["label"][sel])
    z_oof, z_agr = infer(model, tok, oof, device, amp), infer(model, tok, agree, device, amp)
    probe = oof[:16]
    dyn = infer(model, tok, probe, device, amp)
    with torch.no_grad(), torch.autocast(device.type, dtype=torch.float16, enabled=amp):
        x, mask = batch(tok, probe, device, pad_to=job["max_len"])
        full = model(x, mask, torch.from_numpy(tok["task"][probe].astype(np.int64)).to(device)).float().cpu().numpy()
    parity = float(max(np.abs(dyn[int(i)] - full[j])[:N_CLASSES[tok["task"][i]]].max() for j, i in enumerate(probe)))

    def bal_acc(idx, zz, tag):  # argmax balanced accuracy per task / suite (a learning check, not a gate)
        out = {}
        for key in sorted({(meta[i]["kind"], int(tok["task"][i])) for i in idx}):
            sel = [i for i in idx if (meta[i]["kind"], int(tok["task"][i])) == key]
            p = np.array([int(np.argmax(zz[i][:N_CLASSES[key[1]]])) for i in sel])
            y = tok["label"][sel]
            out[f"{tag}/{key[0]}/{TASKS[key[1]]}"] = round(float(np.mean([(p[y == c] == c).mean()
                                                                           for c in np.unique(y)])), 4)
        return out

    def rec(i, zz):
        t = int(tok["task"][i])
        return {"id": ids[i], "kind": meta[i]["kind"], "task": TASKS[t], "fold": k,
                "logits": [round(float(v), 5) for v in zz[i][:N_CLASSES[t]]], "T": temps.get(TASKS[t])}
    (work / f"deberta_oof_{k}.jsonl").write_text("".join(json.dumps(rec(i, z_oof)) + "\n" for i in oof))
    (work / f"deberta_agree_{k}.jsonl").write_text("".join(json.dumps(rec(i, z_agr)) + "\n" for i in agree))
    stats = {"fold": k, "attempt": a.attempt, "amp": amp, "grad_checkpointing": ckpt,
             "phys_batch": phys, "accum": accum, "steps": step,
             "n_fit": len(fit), "n_cal": len(cal), "n_oof": len(oof), "n_agree": len(agree),
             "train_s": round(t_train, 1), "total_s": round(time.time() - t0, 1),
             "rows_per_s": round(seen / t_train, 2),
             "peak_mem_gib": round(peak_gib(), 2),
             "nan_steps": nan_total, "skipped_steps": int(skipped), "parity_max_abs_dynamic_vs_256": parity,
             "T": temps, "loss_first50": round(float(np.mean(run_loss[:50])), 4) if run_loss else None,
             "loss_last50": round(float(np.mean(run_loss[-50:])), 4) if run_loss else None,
             "bal_acc": {**bal_acc(oof, z_oof, "oof"), **bal_acc(agree, z_agr, "agree")},
             "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"}
    (work / f"fold_{k}.json").write_text(json.dumps(stats, indent=1))
    print(json.dumps(stats), flush=True)


if __name__ == "__main__":
    main()
