"""scripts/build_genb_mix.py: Gen B arms differ from train_r2 only in the targets of WANLI, HelpSteer2 and base BoolQ
(and the noisy views of those BoolQ items); the KD arm is the gold anchor with gold on top by the margin."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("bgm", ROOT / "scripts/build_genb_mix.py")
B = importlib.util.module_from_spec(spec)
spec.loader.exec_module(B)


def _it(iid, block, source, gold, keys=("true", "false"), target=None, cgroup=None):
    meta = {"block": block, "label_source": "teacher" if source == "boolq" else "gold_v2"}
    if cgroup:
        meta["cgroup"] = cgroup
    return {"id": iid, "source": source, "type": "noul" if len(keys) == 2 else "choice",
            "options": [{"key": k} for k in keys], "gold": gold,
            "target": target or {k: (0.65 if k == gold else 0.35) for k in keys}, "meta": meta}


def _mix():
    return [_it("w1", "wanli", "wanli", "neutral", ("entailment", "neutral", "contradiction")),
            _it("h1", "helpsteer2", "helpsteer2", "true"),
            _it("b1", "base", "boolq", "false"),
            _it("v2/noise/b1/typo", "noise", "boolq", "false", cgroup="noise|b1"),
            _it("p1", "paws", "paws", "true"),
            _it("j1", "base", "jailbreak", "true")]


PROBS = {"w1": {"keys": ["entailment", "neutral", "contradiction"], "p": [0.5, 0.4, 0.1]},
         "h1": {"keys": ["true", "false"], "p": [0.7, 0.3]},
         "b1": {"keys": ["true", "false"], "p": [0.6, 0.4]}}


def test_gold_arm_smooths_gold_on_boolq_and_its_noise_view_only():
    out, st = B.build(_mix(), {}, "gold")
    by = {x["id"]: x for x in out}
    assert by["b1"]["target"]["false"] > 0.85 and by["v2/noise/b1/typo"]["target"] == by["b1"]["target"]
    assert by["j1"] == _mix()[5] and by["p1"] == _mix()[4] and st["changed"] == 2


def test_kd_arm_is_the_gold_anchor_with_margin():
    out, st = B.build(_mix(), PROBS, "kd", alpha=0.5, margin=0.3)
    by = {x["id"]: x for x in out}
    w = by["w1"]["target"]
    assert w["neutral"] - max(w["entailment"], w["contradiction"]) >= 0.3 - 1e-9
    assert w["neutral"] == pytest.approx(max(0.5 * 1 + 0.5 * 0.4, w["neutral"]))
    h = by["h1"]["target"]
    assert h["true"] == pytest.approx(0.85) and sum(h.values()) == pytest.approx(1)
    b1 = by["b1"]["target"]
    assert by["v2/noise/b1/typo"]["target"] == b1 and b1["false"] > b1["true"]
    assert by["b1"]["meta"]["label_source"] == "gold_kd_dual" and by["b1"]["meta"]["kd"]["margin"] == 0.3
    assert st["changed"] == 4 and by["p1"] == _mix()[4]


def test_a_teacher_target_on_a_gold_only_block_is_refused():
    with pytest.raises(AssertionError, match="p1"):
        B.build(_mix(), {**PROBS, "p1": {"keys": ["true", "false"], "p": [0.5, 0.5]}}, "kd")


def test_item_without_a_teacher_gets_the_gold_arm_target():
    out, _ = B.build(_mix(), {"w1": PROBS["w1"]}, "kd")
    gold_out, _ = B.build(_mix(), {}, "gold")
    assert {x["id"]: x["target"] for x in out}["b1"] == {x["id"]: x["target"] for x in gold_out}["b1"]
    assert np.isclose(sum({x["id"]: x for x in out}["w1"]["target"].values()), 1)


def test_orphan_boolq_noise_view_drops_its_kev_target_in_both_arms():
    orphan = _it("v2/noise/b9/typo", "noise", "boolq", "true", cgroup="noise|b9")  # original not in the mix
    orphan["meta"]["label_source"] = "teacher"
    for mode in ("gold", "kd"):
        out, _ = B.build([*_mix(), orphan], PROBS, mode)
        o = out[-1]
        assert o["target"]["true"] > 0.85 and o["meta"]["label_source"] == "gold_v2", mode


def test_permuted_teacher_keeps_each_task_x_gold_distribution_but_moves_items():
    probs = {f"h{i}": {"task": "hs2", "keys": ["true", "false"], "p": [0.1 * i, 1 - 0.1 * i]} for i in range(1, 9)}
    gold = {f"h{i}": "true" if i % 2 else "false" for i in range(1, 9)}
    perm = B.permute_probs(probs, gold, salt="t")
    assert set(perm) == set(probs)
    for g in ("true", "false"):
        ids = [i for i in probs if gold[i] == g]
        assert sorted(perm[i]["p"][0] for i in ids) == sorted(probs[i]["p"][0] for i in ids)
    assert any(perm[i]["p"] != probs[i]["p"] for i in probs)
    assert perm == B.permute_probs(probs, gold, salt="t")  # deterministic
    assert all(perm[i]["teachers"] == ["permuted"] for i in perm)
