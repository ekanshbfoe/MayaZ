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


def test_soft_arm_c_is_teacher_only_at_tau_soft_with_gold_on_top():
    it = _item(4, gold=1)
    agree = np.array([0.0, 4.0, 1.0, 0.0])  # gold leads by > MARGIN at tau_soft: the pure teacher softmax
    t_c, how_c = L.target(it, agree, tau=1.0, arm="C", tau_soft=3.0)
    assert how_c == "soft" and np.allclose([t_c[k] for k in ("k0", "k1", "k2", "k3")], L.softmax(agree / 3.0))
    disagree = np.array([0.0, 1.0, 1.5, 0.0])  # teacher prefers k2, not > .8: gold lifted on top by the margin
    t_d, how_d = L.target(it, disagree, tau=1.0, arm="C", tau_soft=3.0)
    assert how_d == "soft" and t_d["k1"] - max(v for k, v in t_d.items() if k != "k1") >= 0.15 - 1e-9
    hard = np.array([0.0, -2.0, 6.0, 0.0])  # the against-gold rule reads the gate's tau, not tau_soft
    t_h, how_h = L.target(it, hard, tau=1.0, arm="C", tau_soft=50.0)
    assert how_h == "gold" and t_h == it["target"]


def test_fit_tau_soft_hits_the_mean_p_gold():
    rng = np.random.default_rng(0)
    items, zs = [], {}
    for i in range(200):
        it = {**_item(4, gold=i % 4), "id": f"x{i}"}
        z = rng.normal(0, 0.5, 4)
        z[i % 4] += 4.0
        items.append(it)
        zs[it["id"]] = z
    tau = L.fit_tau_soft(items, zs, tau=1.0, p_gold=0.72)
    got = np.mean([L.target(it, zs[it["id"]], 1.0, "C", tau_soft=tau)[0][it["gold"]] for it in items])
    assert abs(got - 0.72) < 1e-3


def _rows_v2(rng, n=1800, late_penalty=0.0):
    rows = []
    for i in range(n):
        k = [2, 4, 8][i % 3]
        keys = [f"l{x}" for x in rng.choice(60, k, replace=False)]
        g = i % k
        z = rng.normal(0, 0.3, k)
        z[g if i % 10 else (g + 1 + i % 3) % k] += 2.2 + np.log(k - 1) + rng.normal(0, 0.5)  # same p at every K
        hits = []
        for s in L.shifts(k):
            j = L.order(k, s).index(g)
            hits.append((j, bool(np.argmax(z) == g) and not (2 * j >= k and rng.random() < late_penalty)))
        rows.append({"source": ["banking77", "clinc150"][i % 2], "keys": keys, "gold": g, "k": k, "z": z.tolist(),
                     "shift_argmax": [int(np.argmax(z))], "shift_gold_hit": hits})
    return rows


def test_gate_v2_reads_position_within_k_and_lets_a_shared_attractor_pass():
    rng = np.random.default_rng(3)
    rows = _rows_v2(rng)
    cf = {"raw_tv": 0.3, "loo_residual": 0.9}  # v2 ignores the LOO residual; raw_tv stays a pure check
    r = L.gate_v2(rows, cf, [L.wrong_labels(rows)])
    assert r["usable"], r["fails"]
    assert "raw_tv" in r["pure_fails"] and not r["pure_eligible"] and r["gate_version"] == 2
    assert set(r["position_gap_by_bucket"]) == {"2", "3-5", "6-20"}
    late = L.gate_v2(_rows_v2(np.random.default_rng(3), late_penalty=0.3), cf, [L.wrong_labels(rows)])
    assert "position_gap" in late["fails"]
    for r_ in rows:  # every error on one label
        p = int(np.argmax(r_["z"]))
        if p != r_["gold"]:
            r_["keys"][p] = "l_other"
    clean_other = L.wrong_labels(_rows_v2(np.random.default_rng(4)))
    assert "attractor" in L.gate_v2(rows, cf, [clean_other])["fails"]  # this teacher alone: a teacher bias
    shared = L.gate_v2(rows, cf, [L.wrong_labels(rows)])  # the other family errs there too: label ambiguity
    assert "attractor" not in shared["fails"] and shared["attractor_shared"]
    assert "attractor" in L.gate_v2(rows, cf, [])["fails"]  # no second family: cannot be cleared
