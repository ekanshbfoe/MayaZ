"""mayaz.teachers.letters: chat-bias-free letter readout (roadmap §1.2 D5), the Gen 4 teacher gate and target rules."""
import numpy as np
import pytest

from mayaz.teachers import letters as L


def _item(k=4, gold=1, src="banking77"):
    keys = [f"k{i}" for i in range(k)]
    return {"id": f"{src}/x", "source": src, "state": "s", "question": "Which?", "gold": keys[gold],
            "options": [{"key": x, "text": f"text {x}"} for x in keys],
            "target": {x: (0.9 if i == gold else 0.1 / (k - 1)) for i, x in enumerate(keys)}}


def test_shifts_cover_every_letter_for_small_k_and_four_spread_offsets_above():
    assert L.shifts(2) == [0, 1] and L.shifts(4) == [0, 1, 2, 3]
    assert L.shifts(5) == [0, 1, 2, 3] and L.shifts(20) == [0, 5, 10, 15] and L.shifts(26) == [0, 6, 13, 19]


def test_prompt_is_a_raw_completion_ending_in_the_letter_slot_and_follows_the_shift():
    it = _item(3)
    p = L.prompt(it, 1)
    assert p.endswith("Answer: (") and "system" not in p.lower()
    assert p.index("(A) text k1") < p.index("(B) text k2") < p.index("(C) text k0")
    assert L.order(3, 1) == [1, 2, 0]


def test_aggregate_maps_each_shift_back_to_options_and_removes_a_letter_prior():
    # the teacher prefers letter A by +2 on top of the content (option k2 is best by +1)
    k, content = 4, np.array([0.0, 0.0, 1.0, 0.0])
    prior = np.log(L.softmax(np.array([2.0, 0, 0, 0])))
    reads = {s: (content[L.order(k, s)] + np.array([2.0, 0, 0, 0])).tolist() for s in L.shifts(k)}
    z, per_shift = L.aggregate(reads, prior, k)
    assert int(np.argmax(z)) == 2 and np.allclose(L.softmax(z), L.softmax(content), atol=1e-9)
    assert all(int(np.argmax(v)) == 2 for v in per_shift.values())  # debiased: stable across shifts
    z_raw, per_raw = L.aggregate(reads, np.zeros(k), k)
    assert len({int(np.argmax(v)) for v in per_raw.values()}) > 1  # raw: the letter prior moves the argmax


def test_prior_tv_is_zero_for_uniform_and_grows_with_tilt():
    assert L.tv(np.full(4, 0.25), np.full(4, 0.25)) == 0
    assert L.tv(np.array([0.4, 0.2, 0.2, 0.2]), np.full(4, 0.25)) == pytest.approx(0.15)


def test_gate_passes_a_clean_teacher_and_names_each_failed_check():
    rng = np.random.default_rng(0)
    rows = []
    for i in range(600):
        keys = [f"l{x}" for x in rng.choice(60, 4, replace=False)]
        g, z = i % 4, rng.normal(0, 0.3, 4)
        z[g if i % 10 else (g + 1 + i % 3) % 4] += 3.0  # 90 % right, errors spread over many labels
        rows.append({"source": ["banking77", "clinc150"][i % 2], "keys": keys, "gold": g, "z": z.tolist(),
                     "shift_argmax": [int(np.argmax(z))] * 4,
                     "shift_gold_hit": [(s, bool(np.argmax(z) == g)) for s in range(4)]})
    r = L.gate(rows, {"raw_tv": 0.03, "loo_residual": 0.01}, L.GATE)
    assert r["usable"], r["fails"]
    assert r["pure_eligible"] == (r["sharp_share"] <= L.GATE["sharp_share_max"])
    bad = L.gate(rows, {"raw_tv": 0.20, "loo_residual": 0.05}, L.GATE)
    assert not bad["usable"] and bad["fails"] == ["loo_residual"] and "raw_tv" in bad["pure_fails"]
    for r_ in rows[::10]:  # every error now lands on one label: an attractor
        r_["keys"][(r_["gold"] + 1 + rows.index(r_) % 3) % 4] = "l_other"
    assert "attractor" in L.gate(rows, {"raw_tv": 0.03, "loo_residual": 0.01}, L.GATE)["fails"]


def test_targets_pure_where_agreeing_else_the_legacy_kd_blend():
    it = _item(4, gold=1)
    agree = np.array([0.0, 2.0, 1.0, 0.0])
    t_a, how_a = L.target(it, agree, tau=1.0, arm="A")
    assert how_a == "pure" and np.allclose([t_a[k] for k in ("k0", "k1", "k2", "k3")], L.softmax(agree))
    t_b, how_b = L.target(it, agree, tau=1.0, arm="B")
    assert how_b == "legacy" and t_b["k1"] == max(t_b.values()) and abs(sum(t_b.values()) - 1) < 1e-9
    disagree = np.array([0.0, 1.0, 2.5, 0.0])
    t_d, how_d = L.target(it, disagree, tau=1.0, arm="A")
    assert how_d == "legacy" and t_d["k1"] == max(t_d.values())  # gold keeps the top: never learn a teacher error
    hard = np.array([0.0, -2.0, 6.0, 0.0])  # teacher > .8 against gold: likely label noise, no KD at all
    t_h, how_h = L.target(it, hard, tau=1.0, arm="A")
    assert how_h == "gold" and t_h == it["target"]
