"""V2 auxiliary terms: template priors, band penalty, group consistency / margin, grouped batch planning."""
import numpy as np
import torch

from mayaz.train.aux import band_penalty, group_terms, prior_adjustment, template_priors
from mayaz.train.data import plan_epoch
from mayaz.train.loop import TrainConfig, aux_loss
from mayaz.train.loss import soft_cross_entropy


def _noul(gold, t="paws"):
    return {"type": "noul", "gold": gold, "options": [{"key": "true"}, {"key": "false"}], "meta": {"template": t}}


def test_template_prior_from_gold():
    items = [_noul("true")] * 30 + [_noul("false")] * 10
    p = template_priors(items, min_n=20)["paws"]
    assert abs(p["true"] - 31 / 42) < 1e-9 and abs(sum(p.values()) - 1) < 1e-9
    adj = prior_adjustment(items[0], {"paws": p}, ["true", "false"])
    assert adj[0] > adj[1]


def test_mixed_key_sets_get_no_prior():
    items = [_noul("true")] * 30 + [{"type": "choice", "gold": "a", "options": [{"key": "a"}, {"key": "b"}],
                                     "meta": {"template": "paws"}}] * 30
    assert "paws" not in template_priors(items)


def test_band_penalty_only_on_decided_targets():
    logits = torch.zeros(2, 2)  # p_yes = 0.5 for both
    target = torch.tensor([[0.95, 0.05], [0.55, 0.45]])
    pen = band_penalty(logits, target, torch.tensor([0, 0]))
    assert pen[0] > 0 and pen[1] == 0
    assert band_penalty(logits, target, torch.tensor([-1, -1])).sum() == 0


def test_group_terms():
    mask = torch.ones(2, 2, dtype=torch.bool)
    keys = [("true", "false")] * 2
    same = torch.tensor([[2.0, 0.0], [2.0, 0.0]])
    kl, hinge, n = group_terms(same, mask, torch.tensor([0, 0]), keys, ["g", "g"])
    assert n == 1 and kl.item() < 1e-6 and hinge.item() == 0
    kl, hinge, n = group_terms(same, mask, torch.tensor([0, 1]), keys, ["g", "g"])
    assert hinge.item() > 0  # item 2 says yes but its gold is no
    _, _, n = group_terms(same, mask, torch.tensor([0, 0]), keys, ["g", "h"])
    assert n == 0


def test_grouped_plan_keeps_groups_in_one_micro_batch():
    lengths = [10 + i % 7 for i in range(40)]
    units = [[i, i + 1] for i in range(0, 40, 2)]
    plan = plan_epoch(lengths, 8, 64, 0, 0, units)
    seen = sorted(i for st in plan for mb in st for i in mb)
    assert seen == list(range(40))
    for st in plan:
        for mb in st:
            for u in units:
                assert set(u) <= set(mb) or not set(u) & set(mb)


def test_aux_loss_defaults_equal_v1_loss():
    logits = torch.randn(3, 4)
    b = {"target": torch.softmax(torch.randn(3, 4), -1), "opt_mask": torch.ones(3, 4, dtype=torch.bool),
         "weight": torch.tensor([1.0, 0.5, 2.0]), "generated": torch.zeros(3, dtype=torch.bool),
         "prior_adj": torch.zeros(3, 4), "yes_idx": torch.full((3,), -1), "gold": torch.zeros(3, dtype=torch.long)}
    v1 = (soft_cross_entropy(logits, b["target"], b["opt_mask"]) * b["weight"]).sum()
    assert torch.allclose(aux_loss(logits, b, [], 2, TrainConfig(), "cpu"), v1)


def test_logit_adjustment_changes_only_training_loss():
    logits = torch.zeros(1, 2)
    b = {"target": torch.tensor([[1.0, 0.0]]), "opt_mask": torch.ones(1, 2, dtype=torch.bool),
         "weight": torch.ones(1), "generated": torch.zeros(1, dtype=torch.bool),
         "prior_adj": torch.tensor([[np.log(0.9), np.log(0.1)]], dtype=torch.float32),
         "yes_idx": torch.tensor([0]), "gold": torch.zeros(1, dtype=torch.long)}
    plain = aux_loss(logits, b, [], 2, TrainConfig(), "cpu")
    adjusted = aux_loss(logits, b, [], 2, TrainConfig(la_tau=1.0), "cpu")
    assert adjusted < plain  # the prior already explains "true", so less is left for the model to learn


def test_band_penalty_gold_gate_ignores_hedged_soft_targets():
    import torch

    from mayaz.train.aux import band_penalty
    logits = torch.tensor([[0.1, 0.0]])  # p_yes ~ .52: hedging
    hedged_target = torch.tensor([[0.6, 0.4]])  # a teacher soft label inside the band
    yes = torch.tensor([0])
    assert band_penalty(logits, hedged_target, yes).item() == 0.0  # target gate: switched off (R9)
    assert band_penalty(logits, hedged_target, yes, gate="gold").item() > 0.0  # gold gate: still penalised
    assert band_penalty(logits, hedged_target, torch.tensor([-1]), gate="gold").item() == 0.0  # not yes/no
