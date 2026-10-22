"""M3.1/M3.2: train loop on CPU with the tiny config — overfit, checkpoints by samples seen, edge-case rule."""
import json

import numpy as np
import pytest
import torch

from mayaz.model.decision import MayaZ
from mayaz.model.encoder import tiny_config
from mayaz.model.render import TextEncoder
from mayaz.train.data import make_examples
from mayaz.train.evaluate import evaluate, failing_cases, predict
from mayaz.train.loop import TrainConfig, train
from tests.conftest import load_jsonl


@pytest.fixture(scope="module")
def examples():
    from pathlib import Path
    items = load_jsonl(Path(__file__).resolve().parents[1] / "fixtures" / "items.jsonl")
    return make_examples(items, TextEncoder())


def test_overfit_16_items(examples):
    torch.manual_seed(0)
    exs = sorted(examples, key=lambda e: len(e.rendered.input_ids))[:16]  # 16 shortest: keeps the fast tier fast
    ent = np.mean([-(e.target * np.log(e.target)).sum() for e in exs])
    model = MayaZ(tiny_config())
    cfg = TrainConfig(epochs=300, step_samples=16, token_budget=1024, lr_encoder=1e-3, lr_head=3e-3,
                      warmup_frac=0.0, weight_decay=0.0, eval_every_samples=10**9, fp16=False, schedule="constant")
    hist = train(model, exs, [], cfg, out_dir=None, device="cpu", max_steps=300,
                 on_step=lambda loss: loss - ent < 0.02)
    assert hist[-1]["step"] <= 300
    probs = predict(model, exs, device="cpu")
    ce = np.mean([-(e.target * np.log(p)).sum() for e, p in zip(exs, probs, strict=True)])
    assert ce - ent < 0.05, (ce, ent)


def test_checkpoints_at_sample_thresholds(examples, tmp_path):
    torch.manual_seed(0)
    model = MayaZ(tiny_config())
    cfg = TrainConfig(epochs=2, step_samples=4, token_budget=4096, eval_every_samples=10, fp16=False)
    hist = train(model, examples, examples[:6], cfg, out_dir=tmp_path, device="cpu")
    seen = [h["samples"] for h in hist]
    # 21 fixtures, steps of 4 (last step of an epoch holds 1): boundaries 4..20, 21, 25..41, 42.
    # Validation runs at the first step boundary at or past each multiple of 10, plus at the end.
    assert seen == [12, 20, 33, 41, 42]
    assert [h["epoch"] for h in hist][-1] == 2
    for h in hist:
        assert {"accuracy", "soft_ce", "brier", "kl", "ece"} <= set(h["val"]["overall"]) and "train_loss" in h
        assert (tmp_path / f"ckpt_{h['samples']}.pt").exists()
    saved = json.loads((tmp_path / "metrics.json").read_text())
    assert [h["samples"] for h in saved["history"]] == seen
    assert saved["config"]["step_samples"] == 4


def test_failing_cases_rule(examples):
    exs = examples[:3]
    probs = []
    for i, e in enumerate(exs):
        p = e.target.copy()
        if i == 0:  # wrong argmax
            p = np.roll(p, 1) if np.argmax(np.roll(p, 1)) != e.gold else np.ones_like(p) / len(p)
        if i == 1:  # right argmax but severe under-confidence: p(gold) < 0.5 * t(gold)
            p = np.full(len(p), (1 - 0.49 * e.target[e.gold]) / (len(p) - 1))
            p[e.gold] = 0.49 * e.target[e.gold]
        probs.append(p / p.sum())
    rows = failing_cases(exs, probs)
    reasons = {r["id"]: r["reasons"] for r in rows}
    assert exs[2].item["id"] not in reasons
    assert "wrong_argmax" in reasons[exs[0].item["id"]]
    assert "under_confident" in reasons[exs[1].item["id"]]
    r = rows[0]
    assert {"id", "source", "type", "bucket", "gold", "target", "pred", "p_gold", "t_gold", "reasons"} <= set(r)


def test_evaluate_blocks(examples):
    probs = [e.target for e in examples]
    m = evaluate(examples, probs)
    assert m["overall"]["n"] == len(examples)
    assert m["overall"]["brier"] < 1e-9
    assert abs(m["overall"]["soft_ce"] - np.mean([-(e.target * np.log(e.target)).sum() for e in examples])) < 1e-9
    assert set(m["by_bucket"]) <= {"2", "3-5", "6-20", "21+"}


@pytest.mark.gpu
def test_gpu_fp16_training_steps_are_finite(examples, tmp_path):
    torch.manual_seed(0)
    model = MayaZ(tiny_config())
    cfg = TrainConfig(epochs=1, step_samples=8, eval_every_samples=10**9, fp16=True)
    hist = train(model, examples, examples[:4], cfg, out_dir=tmp_path, device="cuda")
    assert np.isfinite(hist[-1]["train_loss"]) and np.isfinite(hist[-1]["val"]["overall"]["soft_ce"])


def test_item_weights_scale_loss_and_down_weight_generated_items_in_epoch_1():
    from mayaz.train.loop import item_weights
    b = {"weight": torch.tensor([1.0, 0.5, 1.0]), "generated": torch.tensor([False, False, True])}
    cfg = TrainConfig(generated_epoch1_weight=0.5)
    assert item_weights(b, 1, cfg).tolist() == [1.0, 0.5, 0.5]
    assert item_weights(b, 2, cfg).tolist() == [1.0, 0.5, 1.0]


def test_zero_weight_items_do_not_move_the_model(examples):
    torch.manual_seed(0)
    exs = [e for e in examples if len(e.rendered.input_ids) < 200][:4]
    zero = [type(e)(**{**e.__dict__, "weight": 0.0}) for e in exs]
    model = MayaZ(tiny_config())
    before = {k: v.clone() for k, v in model.state_dict().items()}
    cfg = TrainConfig(epochs=1, step_samples=4, token_budget=4096, weight_decay=0.0, warmup_frac=0.0,
                      eval_every_samples=10**9, fp16=False)
    train(model, zero, [], cfg, out_dir=None, device="cpu", max_steps=1)
    assert all(torch.equal(before[k], v) for k, v in model.state_dict().items())


def test_evaluate_adds_ci_macro_mae_and_under_confidence(examples):
    from mayaz.train.evaluate import wilson
    lo, hi = wilson(80, 100)
    assert 0.70 < lo < 0.80 < hi < 0.88
    probs = [e.target for e in examples]
    m = evaluate(examples, probs)
    o = m["overall"]
    assert o["acc_lo"] <= o["accuracy"] <= o["acc_hi"]
    assert o["under_conf"] == 0.0
    accs = [b["accuracy"] for b in m["by_source"].values()]
    assert abs(m["macro_source_acc"] - np.mean(accs)) < 1e-12
    assert m["by_type"]["score"]["mae"] >= 0 and "mae" not in m["by_type"].get("noul", {})


def test_soup_averages_weights_and_keeps_shape():
    from mayaz.train.soup import average_states
    a = MayaZ(tiny_config()).state_dict()
    b = {k: v + 2 if v.is_floating_point() else v for k, v in a.items()}
    avg = average_states([a, b])
    k = next(k for k, v in a.items() if v.is_floating_point())
    assert torch.allclose(avg[k], a[k] + 1) and avg.keys() == a.keys()
    assert all(avg[k].shape == a[k].shape for k in a)


def test_ema_decay_is_scaled_to_the_run_and_bias_corrected():
    from mayaz.train.loop import EMA
    m = torch.nn.Linear(2, 2)
    e = EMA(m, total_steps=600, frac=0.1)  # horizon 60 steps -> decay 1 - 1/60
    assert abs(e.decay - (1 - 1 / 60)) < 1e-12
    assert e.decay_at(0) < 0.2 and e.decay_at(10**6) == e.decay  # warm-up correction early, full decay late
    with torch.no_grad():
        m.weight.fill_(1.0)
    for t in range(2000):
        e.update(m, t)
    assert torch.allclose(e.shadow["weight"], torch.ones(2, 2), atol=1e-6)  # converges to constant weights


def test_training_with_ema_ends_on_the_ema_weights(examples):
    exs = examples[:8]
    cfg = dict(epochs=3, step_samples=4, token_budget=4096, eval_every_samples=10**9, fp16=False)
    torch.manual_seed(0)
    plain = MayaZ(tiny_config())
    train(plain, exs, [], TrainConfig(**cfg), out_dir=None, device="cpu")
    torch.manual_seed(0)
    ema = MayaZ(tiny_config())
    train(ema, exs, [], TrainConfig(**cfg, ema_frac=0.2), out_dir=None, device="cpu")
    diff = [not torch.equal(a, b) for a, b in zip(plain.state_dict().values(), ema.state_dict().values(), strict=True)]
    assert any(diff)  # the final weights are the averaged ones, not the last step's


def _lrs_by_param(model, cfg):
    from mayaz.train.loop import _optimizer
    opt = _optimizer(model, cfg)
    ids = {id(p): n for n, p in model.named_parameters()}
    return {ids[id(p)]: g["lr"] for g in opt.param_groups for p in g["params"]}


def test_layerwise_lr_decay_scales_encoder_layers_and_embeddings():
    model = MayaZ(tiny_config())
    n = len(model.encoder.layers)
    lrs = _lrs_by_param(model, TrainConfig(lr_encoder=1e-4, lr_head=3e-4, llrd=0.5))
    top = next(v for k, v in lrs.items() if k.startswith(f"encoder.layers.{n - 1}."))
    bottom = next(v for k, v in lrs.items() if k.startswith("encoder.layers.0."))
    emb = next(v for k, v in lrs.items() if k.startswith("encoder.embeddings."))
    assert abs(top - 1e-4) < 1e-15 and abs(bottom - 1e-4 * 0.5 ** (n - 1)) < 1e-15
    assert abs(emb - 1e-4 * 0.5 ** n) < 1e-15
    assert all(abs(v - 3e-4) < 1e-15 for k, v in lrs.items() if not k.startswith("encoder."))


def test_llrd_one_is_the_previous_optimizer():
    model = MayaZ(tiny_config())
    lrs = _lrs_by_param(model, TrainConfig(lr_encoder=1e-4, lr_head=3e-4))
    assert {round(v, 12) for k, v in lrs.items() if k.startswith("encoder.")} == {1e-4}


def test_balance_yes_trains_and_labels_only_yes_no_items(examples):
    from mayaz.train.loop import yes_no_labels
    labels = yes_no_labels(examples)
    assert all((lab is None) == (e.yes_idx < 0) for lab, e in zip(labels, examples, strict=True))
    torch.manual_seed(0)
    model = MayaZ(tiny_config())
    cfg = TrainConfig(epochs=1, step_samples=4, token_budget=4096, eval_every_samples=10**9, fp16=False,
                      balance_yes=True)
    assert train(model, examples, [], cfg, out_dir=None, device="cpu")[-1]["samples"] == len(examples)


def test_unknown_config_values_are_refused():
    """P24: a typo in a string knob must not silently train the default."""
    from mayaz.train.loop import TrainConfig
    with pytest.raises(ValueError, match="band_gate"):
        TrainConfig(band_gate="glod")
    with pytest.raises(ValueError, match="schedule"):
        TrainConfig(schedule="cosin")
    TrainConfig(band_gate="gold", schedule="constant")


def test_on_epoch_is_called_after_every_epoch(examples):
    torch.manual_seed(0)
    exs = sorted(examples, key=lambda e: len(e.rendered.input_ids))[:8]
    cfg = TrainConfig(epochs=3, step_samples=4, token_budget=1024, eval_every_samples=10**9, fp16=False)
    calls = []
    train(MayaZ(tiny_config()), exs, [], cfg, out_dir=None, device="cpu", log=lambda m: None,
          on_epoch=lambda e, m: calls.append((e, m.training)))
    assert calls == [(1, True), (2, True), (3, True)]
