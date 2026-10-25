"""Training loop: per-item weighted soft-CE, AdamW with separate encoder/head learning rates, warmup + cosine,
fp16 autocast on CUDA, gradient accumulation under a padded-token budget, and validation every
`eval_every_samples` training samples. An auxiliary soft target is folded into the item's target and weight at
build time (CE(t) + λ·CE(a) = (1 + λ)·CE((t + λa) / (1 + λ))), so the loss stays a single soft-CE."""
from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import torch

from mayaz.train.aux import band_penalty, group_terms, listwise, pair_contrast
from mayaz.train.data import Example, consistency_units, plan_epoch, to_batch
from mayaz.train.evaluate import MODEL_KEYS, evaluate, predict
from mayaz.train.loss import soft_cross_entropy


@dataclass
class TrainConfig:
    epochs: int = 3
    step_samples: int = 64  # effective batch (items per optimizer step)
    token_budget: int = 16384  # padded tokens per micro-batch
    lr_encoder: float = 5e-5
    lr_head: float = 3e-4
    weight_decay: float = 0.01
    warmup_frac: float = 0.05
    schedule: str = "cosine"  # or "constant"
    grad_clip: float = 1.0
    eval_every_samples: int = 20_000
    fp16: bool = True  # CUDA only; T4 has no bf16
    seed: int = 0
    generated_epoch1_weight: float = 0.5  # synthetic items count half in epoch 1, fully after
    # V2 auxiliary terms (mayaz.train.aux); all 0 = the V1 loss exactly
    la_tau: float = 0.0  # training-time logit adjustment by the template prior
    band_weight: float = 0.0  # yes/no hedging band penalty
    band_gate: str = "target"  # "gold": apply it to every yes/no item, whatever its soft target (R9)
    consist_weight: float = 0.0  # symmetric KL between agreeing items of one cgroup
    margin_weight: float = 0.0  # hinge margin between disagreeing items of one cgroup
    margin: float = 1.0
    contrast_weight: float = 0.0  # g19: ranking hinge across a disagreeing pair of one cgroup (aux.pair_contrast)
    contrast_margin: float = 2.0
    contrast_prefix: str = "paws|"  # only cgroups with this prefix (g19: the PAWS minimal pairs)
    listwise_weight: float = 0.0  # g21: Plackett-Luce NLL of the target's strict option order (aux.listwise)
    listwise_min_k: int = 3  # items with at least this many options; >= 3 keeps every two-option item untouched
    listwise_gap: float = 1e-4  # target gap a rank needs over its neighbours to count as ordered
    listwise_ranks: int = 0  # top-m ListMLE: at most this many ranks per item (0 = the whole strict order)
    # V2 Phase 0 stability knobs (off = the previous training exactly)
    ema_frac: float = 0.0  # EMA of weights, horizon = this fraction of the run's optimiser steps; 0 = off
    llrd: float = 1.0  # layer-wise lr decay: encoder layer i gets lr_encoder * llrd**(n - 1 - i), embeddings llrd**n
    balance_yes: bool = False  # spread each template's yes and no items evenly through every epoch

    def __post_init__(self) -> None:  # P24: a mistyped value must not silently train the default
        for name, allowed in (("band_gate", ("target", "gold")), ("schedule", ("cosine", "constant"))):
            if getattr(self, name) not in allowed:
                raise ValueError(f"{name}={getattr(self, name)!r}; expected one of {allowed}")
        if self.listwise_min_k < 3:
            raise ValueError(f"listwise_min_k={self.listwise_min_k}; it must be >= 3 (two-option items untouched)")


class EMA:
    """Exponential moving average of the trainable weights (R18): decay scaled to the run, 1 - 1/(frac * total),
    so a 600-step run gets ~0.99 instead of a fixed 0.999 whose 1,000-step window exceeds it; the per-step decay is
    warm-up corrected, min(decay, (1 + t) / (10 + t)), so early weights do not dominate. fp32 shadow copy."""

    def __init__(self, model, total_steps: int, frac: float):
        self.decay = 1.0 - 1.0 / max(1.0, frac * total_steps)
        self.shadow = {k: p.detach().float().clone() for k, p in model.named_parameters() if p.requires_grad}

    def decay_at(self, step: int) -> float:
        return min(self.decay, (1 + step) / (10 + step))

    @torch.no_grad()
    def update(self, model, step: int) -> None:
        d = self.decay_at(step)
        for k, p in model.named_parameters():
            if k in self.shadow:
                self.shadow[k].mul_(d).add_(p.detach().float(), alpha=1 - d)

    @torch.no_grad()
    def copy_to(self, model) -> None:
        for k, p in model.named_parameters():
            if k in self.shadow:
                p.copy_(self.shadow[k].to(p.dtype))


def yes_no_labels(examples: list[Example]) -> list[str | None]:
    """Per item "<template>|true" or "<template>|false" for yes/no items (template = meta.template, else the
    source), else None."""
    out = []
    for e in examples:
        if e.yes_idx < 0:
            out.append(None)
            continue
        tpl = e.item.get("meta", {}).get("template") or e.item.get("source", "noul")
        out.append(f"{tpl}|{e.keys[e.gold]}")
    return out


def item_weights(b: dict[str, torch.Tensor], epoch: int, cfg: TrainConfig) -> torch.Tensor:
    w = b["weight"].clone()
    if epoch == 1:
        w[b["generated"]] *= cfg.generated_epoch1_weight
    return w


def _lr_lambda(cfg: TrainConfig, total: int):
    warm = max(1, int(cfg.warmup_frac * total)) if cfg.warmup_frac > 0 else 0

    def f(step: int) -> float:
        if step < warm:
            return (step + 1) / warm
        if cfg.schedule == "constant":
            return 1.0
        return 0.5 * (1 + math.cos(math.pi * min(1.0, (step - warm) / max(1, total - warm))))
    return f


def _encoder_lr(name: str, cfg: TrainConfig, n_layers: int) -> float:
    if cfg.llrd == 1.0 or not n_layers:
        return cfg.lr_encoder
    if name.startswith("encoder.layers."):
        return cfg.lr_encoder * cfg.llrd ** (n_layers - 1 - int(name.split(".")[2]))
    if name.startswith("encoder.embeddings."):
        return cfg.lr_encoder * cfg.llrd ** n_layers
    return cfg.lr_encoder  # final norm: as the top layer


def _optimizer(model, cfg: TrainConfig) -> torch.optim.Optimizer:
    groups = {}
    n_layers = len(getattr(getattr(model, "encoder", None), "layers", []))
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        lr = _encoder_lr(name, cfg, n_layers) if name.startswith("encoder.") else cfg.lr_head
        wd = cfg.weight_decay if p.ndim >= 2 and "embeddings" not in name else 0.0
        groups.setdefault((lr, wd), []).append(p)
    return torch.optim.AdamW([{"params": ps, "lr": lr, "weight_decay": wd} for (lr, wd), ps in groups.items()])


def aux_loss(logits: torch.Tensor, b: dict, exs: list[Example], epoch: int, cfg: TrainConfig,
             device: str) -> torch.Tensor:
    """Sum over the micro-batch of the weighted soft-CE plus the enabled V2 terms (not yet divided by n)."""
    target, mask = b["target"].to(device), b["opt_mask"].to(device)
    adjusted = logits.float() + cfg.la_tau * b["prior_adj"].to(device) if cfg.la_tau else logits
    per_item = soft_cross_entropy(adjusted, target, mask)
    w = item_weights(b, epoch, cfg).to(device)
    if cfg.band_weight:
        per_item = per_item + cfg.band_weight * band_penalty(logits, target, b["yes_idx"].to(device),
                                                             cfg.band_gate)
    loss = (per_item * w).sum()
    if cfg.consist_weight or cfg.margin_weight:
        kl, hinge, _ = group_terms(logits, mask, b["gold"], [tuple(e.keys) for e in exs], [e.cgroup for e in exs],
                                   cfg.margin)
        loss = loss + cfg.consist_weight * kl + cfg.margin_weight * hinge
    if cfg.contrast_weight:
        c, _ = pair_contrast(logits, mask, b["gold"], [tuple(e.keys) for e in exs], [e.cgroup for e in exs],
                             cfg.contrast_margin, cfg.contrast_prefix)
        loss = loss + cfg.contrast_weight * c
    if cfg.listwise_weight:
        lw, _ = listwise(logits, mask, target, cfg.listwise_min_k, cfg.listwise_gap, w, cfg.listwise_ranks)
        loss = loss + cfg.listwise_weight * lw
    return loss


def save_checkpoint(model, path: Path, **extra) -> None:
    torch.save({"model": model.state_dict(), "enc_cfg": asdict(model.enc_cfg), "head_cfg": asdict(model.head_cfg),
                **extra}, path)


def train(model, train_ex: list[Example], val_ex: list[Example], cfg: TrainConfig, out_dir: Path | None,
          device: str = "cpu", max_steps: int | None = None, log=print, on_step=None, on_epoch=None) -> list[dict]:
    """on_step(step_loss) is called after every optimizer step; a truthy return ends training early.
    on_epoch(epoch, model) is called after every epoch (the last one cut short by max_steps) with the raw weights."""
    out_dir = Path(out_dir) if out_dir is not None else None
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
    fp16 = cfg.fp16 and device.startswith("cuda")
    model.to(device).train()
    lengths = [len(e.rendered.input_ids) for e in train_ex]
    grouped = cfg.consist_weight > 0 or cfg.margin_weight > 0 or cfg.contrast_weight > 0
    units = consistency_units(train_ex) if grouped else None
    balance = yes_no_labels(train_ex) if cfg.balance_yes else None
    plans = [plan_epoch(lengths, cfg.step_samples, cfg.token_budget, cfg.seed, ep, units, balance)
             for ep in range(cfg.epochs)]
    total = sum(len(p) for p in plans)
    if max_steps is not None:
        total = min(total, max_steps)
    opt = _optimizer(model, cfg)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, _lr_lambda(cfg, total))
    ema = EMA(model, total, cfg.ema_frac) if cfg.ema_frac > 0 else None
    scaler = torch.amp.GradScaler("cuda", enabled=fp16)
    history: list[dict] = []
    samples = step = 0
    next_eval = cfg.eval_every_samples
    losses: list[float] = []
    t0 = time.time()

    def checkpoint(epoch: int) -> None:
        val = None
        if val_ex:
            val = evaluate(val_ex, predict(model, val_ex, device, fp16=fp16))
        rec = {"samples": samples, "step": step, "epoch": epoch,
               "train_loss": sum(losses) / max(1, len(losses)), "lr_head": sched.get_last_lr()[-1],
               "elapsed_s": round(time.time() - t0, 1), "val": val}
        history.append(rec)
        losses.clear()
        v = val["overall"] if val else {}
        log(f"[ckpt] samples={samples} step={step}/{total} epoch={epoch} train_loss={rec['train_loss']:.4f} "
            + " ".join(f"val_{k}={v[k]:.4f}" for k in ("accuracy", "soft_ce", "brier") if k in v))
        if out_dir is not None:
            save_checkpoint(model, out_dir / f"ckpt_{samples}.pt", samples=samples, step=step)
            (out_dir / "metrics.json").write_text(json.dumps({"config": asdict(cfg), "history": history}, indent=1))

    epoch = 0
    for epoch, plan in enumerate(plans, start=1):
        for mbs in plan:
            if max_steps is not None and step >= max_steps:
                break
            n = sum(len(mb) for mb in mbs)
            opt.zero_grad(set_to_none=True)
            step_loss = 0.0
            for mb in mbs:
                exs = [train_ex[i] for i in mb]
                b = to_batch(exs)
                with torch.autocast("cuda", dtype=torch.float16, enabled=fp16):
                    logits = model(**{k: b[k].to(device) for k in MODEL_KEYS})
                loss = aux_loss(logits, b, exs, epoch, cfg, device) / n
                scaler.scale(loss).backward()
                step_loss += loss.item()
            if not math.isfinite(step_loss):
                raise FloatingPointError(f"non-finite loss {step_loss} at step {step}")
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            scaler.step(opt)
            scaler.update()
            sched.step()
            if ema is not None:
                ema.update(model, step)
            samples += n
            step += 1
            losses.append(step_loss)
            if step % 50 == 0:
                log(f"step {step}/{total} samples={samples} loss={step_loss:.4f} ({time.time() - t0:.0f}s)")
            if on_step is not None and on_step(step_loss):
                max_steps = step
            if samples >= next_eval:
                checkpoint(epoch)
                while next_eval <= samples:
                    next_eval += cfg.eval_every_samples
        if on_epoch is not None:
            on_epoch(epoch, model)
        if max_steps is not None and step >= max_steps:
            break
    if ema is not None:  # the run's result is the averaged weights; the final checkpoint evaluates them
        ema.copy_to(model)
        if history and history[-1]["samples"] == samples:
            history.pop()
    if not history or history[-1]["samples"] != samples:
        checkpoint(epoch)
    return history
