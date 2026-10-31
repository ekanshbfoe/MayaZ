"""scripts/v2_judge_generation.py: helpers (archiving must never keep a corrupt or placeholder weight file)."""
import importlib.util
import json
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("v2_judge", ROOT / "scripts" / "v2_judge_generation.py")
J = importlib.util.module_from_spec(spec)
spec.loader.exec_module(J)

HTML_502 = b"<html><head><title>502 Server Error</title></head><body>temporary error</body></html>"


def test_valid_ckpt_rejects_html_error_page_and_accepts_zip(tmp_path):
    bad = tmp_path / "ckpt.pt"
    bad.write_bytes(HTML_502)
    assert not J.valid_weight(bad)
    good = tmp_path / "good.pt"
    with zipfile.ZipFile(good, "w") as z:
        z.writestr("archive/data.pkl", bytes(range(256)) * 16)  # a real checkpoint is tens of MB
    assert J.valid_weight(good)
    assert not J.valid_weight(tmp_path / "missing.pt")


def test_valid_onnx_rejects_html_error_page(tmp_path):
    bad = tmp_path / "mayaz_fp32.onnx"
    bad.write_bytes(HTML_502)
    assert not J.valid_weight(bad)


def _g(cid, seed, lr=1e-4, status="ok", calib=0.77, proxy=None, targets=("wide_k",), recipe=None):
    cand = {"cid": cid, "seed": seed, "head_seed": 1, "train_file": "train_h3.jsonl",
            "train": {"lr_encoder": lr, "epochs": 6}, "render": {}, "targets": list(targets)}
    if recipe:
        cand["recipe"] = recipe
    g = {"cid": cid, "status": status, "cand": cand, "calib_dev": {"accuracy": calib}}
    if proxy is not None:
        g["proxy_dev"] = {"accuracy": proxy}
    return g


def _proxy(path, score_a=0.52):
    import json
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"score": score_a, "score_by_half": {"A": score_a, "B": score_a},
                                "correct": {"proxy/intent/x/0": 1}}))  # 17M proxy ids (tiers.check_proxy_scores)


def _base_seeds(tmp_path, n=3, score_a=0.52):
    seeds = []
    for i in range(n):
        _proxy(tmp_path / f"base/proxy/b{i}.json", score_a + 0.002 * i)
        seeds.append({"id": f"b{i}", "gate1_preds": "x", "jev_run": "y", "calib_dev_acc": 0.77,
                      "proxy": f"base/proxy/b{i}.json"})
    return seeds


def test_group_recipes_ignores_seeds_and_names_groups():
    gen = [_g("a-s0", 0, recipe="A"), _g("b-s0", 0, lr=2e-4, recipe="B"), _g("a-s1", 1, recipe="A"),
           _g("x", 2, status="crashed", recipe="A")]
    groups = J.group_recipes(gen)
    assert {k: [g["cid"] for g in v] for k, v in groups.items()} == {"A": ["a-s0", "a-s1"], "B": ["b-s0"]}


def test_calib_dev_criterion_is_mean_vs_mean_with_robust_floor():
    c = J.calib_dev_recipe([0.77, 0.76, 0.78, 0.77, 0.75], [0.76, 0.77, 0.765, 0.775])
    assert c["status"] == "PASS" and abs(c["acc_a"] - 0.766) < 1e-9
    assert J.calib_dev_recipe([0.77, 0.76, 0.78, 0.77, 0.75], [0.70, 0.71, 0.72, 0.70])["status"] == "FAIL"


def test_promotion_tie_break_never_uses_jevbench():
    passed = [{"recipe": "A", "proxy_dev": 0.60, "calib_dev": 0.78, "jevbench": 0.50},
              {"recipe": "B", "proxy_dev": 0.62, "calib_dev": 0.77, "jevbench": 0.40}]
    assert J.pick_recipe(passed)["recipe"] == "B"  # proxy-dev mean decides, JevBench ignored
    passed[1]["proxy_dev"] = None
    with pytest.raises(SystemExit, match="proxy"):  # Fable Q1: never a silent fallback to calib-dev
        J.pick_recipe(passed)


def test_group_recipes_refuses_one_name_for_two_configs():
    import pytest
    gen = [_g("a", 0, recipe="X"), _g("b", 0, lr=2e-4, recipe="X")]
    with pytest.raises(ValueError, match="X"):
        J.group_recipes(gen)


def test_rss_from_jevbench_run_lets_a_recipe_pass_with_latency_pending():
    res = {"criteria": {"G1_target": {"status": "PASS"}, "G2_jevbench": {"status": "PASS", "vmhwm_max_mb_run": 299.0},
                        "rss": {"status": "PENDING"}, "latency": {"status": "PENDING"}}}
    J.resolve_rss(res)
    assert res["criteria"]["rss"]["status"] == "PASS" and J.effective(res) == "PASS"
    res["criteria"]["G2_jevbench"]["vmhwm_max_mb_run"] = 410.0
    res["criteria"]["rss"] = {"status": "PENDING"}
    J.resolve_rss(res)
    assert J.effective(res) == "FAIL"
    res["criteria"]["G2_jevbench"]["vmhwm_max_mb_run"] = float("nan")
    res["criteria"]["rss"] = {"status": "PENDING"}
    J.resolve_rss(res)
    assert J.effective(res) == "PENDING"  # no measurement: never a silent pass


def test_judge_recipes_end_to_end_promotes_a_passing_recipe(tmp_path, monkeypatch):
    import json
    import types
    gr = tmp_path / "run"
    gen = [_g(f"r-s{s}", s, recipe="R", calib=0.78) for s in range(2)]
    for g in gen:
        (gr / f"gate1/{g['cid']}").mkdir(parents=True)
        (gr / f"gate1/{g['cid']}/preds_mayaz-17m_s0.jsonl").write_text("")
        (gr / f"jevbench/{g['cid']}/mayaz-17m-C").mkdir(parents=True)
        (gr / f"jevbench/{g['cid']}/mayaz-17m-C/results.jsonl").write_text("")
        _proxy(gr / f"proxy/{g['cid']}.json", 0.53)
    best = {"id": "M1", "seeds": _base_seeds(tmp_path)}
    (tmp_path / "best.json").write_text(json.dumps(best))
    rule = J.jev_rule()

    def fake_run(cmd, **kw):  # the immutable ratchet, stubbed: every criterion passes
        out = cmd[cmd.index("--out") + 1]
        crit = {"G1_target": {"status": "PASS"}, "G1_others": {"status": "PASS"}, "order": {"status": "PASS"},
                "G1_stability": {"status": "PASS"},
                "G2_jevbench": {"status": "PASS", "acc_b": 0.45, "rule": rule, "vmhwm_max_mb_run": 300.0},
                "rss": {"status": "PENDING"}, "latency": {"status": "PENDING"}}
        Path(out).write_text(json.dumps({"verdict": "PENDING", "criteria": crit, "candidate_runs": 2}))
    monkeypatch.setattr(J.subprocess, "run", fake_run)
    monkeypatch.setattr(J, "ROOT", tmp_path)
    monkeypatch.setattr(J, "R", tmp_path)
    (tmp_path / "doc/runs").mkdir(parents=True)
    args = types.SimpleNamespace(gen="gX", ratchet_dir=None, best=str(tmp_path / "best.json"))
    J.judge_recipes(args, best, gen, gr, gr, "ts")
    new = json.loads((tmp_path / "best.json").read_text())
    assert new["recipe"] == "R" and len(new["seeds"]) == 2
    assert all(x["proxy"].endswith(f"proxy/{x['id']}.json") for x in new["seeds"])
    res = json.loads((tmp_path / "doc/runs/ratchet_gX-R.json").read_text())
    assert res["criteria"]["proxy_dev"]["status"] == "PASS" and res["criteria"]["proxy_dev"]["half"] == "A"


def _stub_pass(monkeypatch, tmp_path):
    import json
    rule = J.jev_rule()

    def fake_run(cmd, **kw):
        out = cmd[cmd.index("--out") + 1]
        crit = {"G1_target": {"status": "PASS"}, "G2_jevbench": {"status": "PASS", "acc_b": 0.45, "rule": rule,
                                                                 "vmhwm_max_mb_run": 300.0},
                "latency": {"status": "PENDING"}}
        Path(out).write_text(json.dumps({"verdict": "PENDING", "criteria": crit, "candidate_runs": 2}))
    monkeypatch.setattr(J.subprocess, "run", fake_run)
    monkeypatch.setattr(J, "ROOT", tmp_path)
    monkeypatch.setattr(J, "R", tmp_path)
    (tmp_path / "doc/runs").mkdir(parents=True, exist_ok=True)


def _complete_runs(gr, gen, proxy=True):
    for g in gen:
        (gr / f"gate1/{g['cid']}").mkdir(parents=True)
        (gr / f"gate1/{g['cid']}/preds_mayaz-17m_s0.jsonl").write_text("")
        (gr / f"jevbench/{g['cid']}/mayaz-17m-C").mkdir(parents=True)
        (gr / f"jevbench/{g['cid']}/mayaz-17m-C/results.jsonl").write_text("")
        if proxy:
            _proxy(gr / f"proxy/{g['cid']}.json", 0.53)


def test_judge_recipes_never_promotes_a_recipe_without_proxy_scores(tmp_path, monkeypatch):
    import json
    import types
    gr = tmp_path / "run"
    gen = [_g(f"r-s{s}", s, recipe="R", calib=0.80) for s in range(2)]
    _complete_runs(gr, gen, proxy=False)
    best = {"id": "M1", "seeds": _base_seeds(tmp_path)}
    (tmp_path / "best.json").write_text(json.dumps(best))
    _stub_pass(monkeypatch, tmp_path)
    J.judge_recipes(types.SimpleNamespace(gen="gX", ratchet_dir=None, best=str(tmp_path / "best.json")), best, gen,
                    gr, gr, "ts")
    assert json.loads((tmp_path / "best.json").read_text())["id"] == "M1"  # not promoted on calib-dev
    rec = json.loads((tmp_path / "judged_gX.json").read_text())["recipes"][0]
    assert rec["verdict"] == "PENDING" and rec["proxy_dev"] is None


def test_judge_recipes_refuses_a_baseline_without_proxy_scores(tmp_path, monkeypatch):
    import types
    gr = tmp_path / "run"
    gen = [_g(f"r-s{s}", s, recipe="R") for s in range(2)]
    _complete_runs(gr, gen)
    best = {"id": "M1", "seeds": [{"id": f"b{i}", "gate1_preds": "x", "jev_run": "y", "calib_dev_acc": 0.77}
                                  for i in range(3)]}
    _stub_pass(monkeypatch, tmp_path)
    with pytest.raises(SystemExit, match="proxy"):
        J.judge_recipes(types.SimpleNamespace(gen="gX", ratchet_dir=None, best=str(tmp_path / "x.json")), best, gen,
                        gr, gr, "ts")


def test_judge_recipes_drops_runs_without_jevbench_instead_of_crashing(tmp_path, monkeypatch):
    import json
    import types
    gr = tmp_path / "run"
    gen = [_g(f"r-s{s}", s, recipe="R", calib=0.78) for s in range(3)]
    for g in gen:
        (gr / f"gate1/{g['cid']}").mkdir(parents=True)
        (gr / f"gate1/{g['cid']}/preds_mayaz-17m_s0.jsonl").write_text("")
    for g in gen[:2]:  # the third run's JevBench output is missing
        (gr / f"jevbench/{g['cid']}/mayaz-17m-C").mkdir(parents=True)
        (gr / f"jevbench/{g['cid']}/mayaz-17m-C/results.jsonl").write_text("")
    best = {"id": "M1", "seeds": _base_seeds(tmp_path)}
    (tmp_path / "best.json").write_text(json.dumps(best))
    seen = {}

    def fake_run(cmd, **kw):
        seen["b"] = cmd[cmd.index("--b-gate1") + 1].split(",")
        out = cmd[cmd.index("--out") + 1]
        Path(out).write_text(json.dumps({"verdict": "FAIL", "criteria": {"G1_target": {"status": "FAIL"}}}))
    monkeypatch.setattr(J.subprocess, "run", fake_run)
    monkeypatch.setattr(J, "ROOT", tmp_path)
    monkeypatch.setattr(J, "R", tmp_path)
    (tmp_path / "doc/runs").mkdir(parents=True)
    J.judge_recipes(types.SimpleNamespace(gen="gX", ratchet_dir=None, best=str(tmp_path / "best.json")), best, gen,
                    gr, gr, "ts")
    assert len(seen["b"]) == 2  # judged on the two complete runs
    rec = json.loads((tmp_path / "judged_gX.json").read_text())["recipes"][0]
    assert rec["dropped_runs"] == ["r-s2"]


def _noul_items():
    return [{"id": f"{fam}{i}", "type": "noul", "gold": "true" if i % 2 else "false",
             "meta": {"family": fam, "half": "AB"[i % 2]}} for fam in ("fact", "adequacy") for i in range(8)] + \
        [{"id": f"c{i}", "type": "choice", "gold": "a", "meta": {"family": "intent", "half": "A"}} for i in range(4)]


def test_noul_score_is_balanced_accuracy_over_both_halves_of_the_yes_no_families_only():
    items = _noul_items()
    correct = {it["id"]: int(it["gold"] == "true") for it in items}  # a yes-always head
    correct.update({f"c{i}": 0 for i in range(4)})
    assert J.noul_score(items, correct) == pytest.approx(0.5)


def test_improvement_criterion_needs_a_gain_beyond_the_seed_floor():
    ref = [0.60, 0.61, 0.59, 0.60]
    assert J.improvement_criterion(ref, [0.60, 0.62, 0.61, 0.60])["status"] == "FAIL"  # +0.5 pt < 1 pt floor
    assert J.improvement_criterion(ref, [0.63, 0.64, 0.62, 0.63])["status"] == "PASS"
    assert J.improvement_criterion(ref, [None, 0.7, 0.7, 0.7])["status"] == "MISSING"


def test_contrast_criteria_compare_the_recipe_with_each_named_reference():
    scores = {"kd": [0.66, 0.67, 0.65, 0.66], "gold": [0.60] * 4, "perm": [0.655, 0.66, 0.66, 0.665]}
    spec = {"metric": "proxy_noul_bal_acc", "over": ["gold", "perm", "absent"]}
    crit = J.contrast_criteria("kd", spec, scores)
    assert crit["noul_vs_gold"]["status"] == "PASS" and crit["noul_vs_perm"]["status"] == "FAIL"
    assert crit["noul_vs_absent"]["status"] == "MISSING"


def test_a_recipe_judged_without_target_slices_gets_a_no_regression_g1():
    res = {"criteria": {"G1_target": {"status": "FAIL", "slices": {}, "missing": [""]},
                        "G1_others": {"status": "PASS", "worse": {}}}}
    J.no_target_g1(res)
    assert res["criteria"]["G1_target"]["status"] == "PASS" and res["criteria"]["G1_others"]["status"] == "PASS"
    real = {"criteria": {"G1_target": {"status": "FAIL", "slices": {}, "missing": ["wide_k"]}}}
    with pytest.raises(AssertionError):
        J.no_target_g1(real)


def test_amendment_overrides_targets_and_is_recorded():
    gen = [{"cid": "g-a-s0", "status": "ok", "cand": {"recipe": "a", "targets": ["paws"]}},
           {"cid": "g-b-s0", "status": "ok", "cand": {"recipe": "b", "targets": ["paws"]}}]
    amend = {"targets": [], "judge": True, "prefer": "b", "decided": "2026-10-18", "reason": "roadmap gate"}
    out = J.apply_amendment(gen, amend)
    assert all(g["cand"]["targets"] == [] and g["cand"]["judge"] for g in out)
    assert gen[0]["cand"]["targets"] == ["paws"]  # the kernel's record is not mutated


def test_preferred_recipe_is_promoted_when_it_passes():
    passed = [{"recipe": "m1", "verdict": "PASS", "proxy_dev": 0.60, "calib_dev": 0.77},
              {"recipe": "stab", "verdict": "PASS", "proxy_dev": 0.59, "calib_dev": 0.76}]
    assert J.pick_recipe(passed, prefer="stab")["recipe"] == "stab"
    assert J.pick_recipe(passed)["recipe"] == "m1"
    assert J.pick_recipe(passed[:1], prefer="stab")["recipe"] == "m1"


def test_contrast_diagnostics_bootstraps_items_and_splits_families():
    items = _noul_items()
    ref = [{it["id"]: int(it["gold"] == "true") for it in items}] * 2
    cand = [{it["id"]: 1 for it in items}] * 2
    d = J.contrast_diagnostics(items, ref, cand, n_boot=200)
    same = J.contrast_diagnostics(items, ref, ref, n_boot=200)
    assert d["delta"] == pytest.approx(0.5) and same["delta"] == 0 and same["ci95_items"] == [0, 0]
    assert set(d["by_family"]) == {"fact", "adequacy"} and d["mde"] == pytest.approx(2.8 * d["se_items"])
    better = [{it["id"]: 1 for it in items}] * 2
    worse = [{it["id"]: 0 for it in items}] * 2
    up = J.contrast_diagnostics(items, worse, better, n_boot=200)
    assert up["delta"] == pytest.approx(1.0) and up["ci95_items"][0] == pytest.approx(1.0)


def test_amendment_can_add_a_contrast_over_the_incumbent():
    gen = [{"cid": "g13-kd-s0", "cand": {"recipe": "kd", "judge": True}}]
    out = J.apply_amendment(gen, {"contrast": {"metric": "proxy_noul_bal_acc", "over": ["baseline"]}})
    assert out[0]["cand"]["contrast"]["over"] == ["baseline"] and "contrast" not in gen[0]["cand"]


def test_selection_drops_a_family_whose_block_is_in_training(tmp_path):
    assert J.excluded_families([["base"], ["base", "wanli"]]) == []
    assert J.excluded_families([["base"], ["base", "musique"]]) == ["multi_hop_long"]
    items = [{"id": f"proxy/{f}{i}", "type": "choice", "gold": "a", "source": "x",
              "meta": {"family": f, "half": "A"}} for f in ("intent", "multi_hop_long") for i in range(2)]
    p = tmp_path / "run.json"
    p.write_text(json.dumps({"score_by_half": {"A": 0.5}, "correct": {f"proxy/{k}": v for k, v in {
        "intent0": 1, "intent1": 1, "multi_hop_long0": 0, "multi_hop_long1": 0}.items()}}))
    assert J.selection_a(p, items, []) == 0.5  # no exclusion: the kernel's own score
    assert J.selection_a(p, items, ["multi_hop_long"]) == 1.0


def test_proxy_split_separates_sources_in_training_from_unseen():
    items = [{"id": "e", "type": "choice", "gold": "a", "source": "squad", "meta": {"family": "extraction"}},
             {"id": "f", "type": "choice", "gold": "a", "source": "boolq", "meta": {"family": "fact"}},
             {"id": "m", "type": "choice", "gold": "a", "source": "musique", "meta": {"family": "multi_hop_long"}}]
    runs = [{"e": 1, "f": 0, "m": 1}, {"e": 0, "f": 0, "m": 1}]
    sp = J.proxy_split(items, runs, ["base", "helpsteer2"])
    assert sp["in_training"] == {"score": 0.0, "n": 1, "families": ["fact"]}
    assert sp["unseen"]["n"] == 2 and sp["unseen"]["score"] == 0.75
    assert J.proxy_split(items, runs, ["base", "musique"])["in_training"]["n"] == 2


def test_contrast_criteria_name_follows_the_metric():
    scores = {"kd": [0.60, 0.61, 0.62, 0.63], "baseline": [0.50, 0.51, 0.52, 0.53]}
    crit = J.contrast_criteria("kd", {"metric": "yesno_dev_bal_acc", "over": ["baseline"]}, scores)
    assert list(crit) == ["yesno_vs_baseline"] and crit["yesno_vs_baseline"]["status"] == "PASS"


def test_amendment_passes_a_reported_only_contrast_through():
    gen = [{"cid": "g15-a-s0", "cand": {"recipe": "a"}}]
    spec = {"metric": "yesno_dev_bal_acc", "over": ["baseline"], "decides": False}
    out = J.apply_amendment(gen, {"targets": ["needle"], "judge": True, "contrast": spec})
    assert out[0]["cand"]["contrast"]["decides"] is False and out[0]["cand"]["targets"] == ["needle"]


def test_rss_reads_the_recipe_own_runs_and_keeps_the_any_run_value(tmp_path):
    jevs = []
    for i, peak in enumerate((296.9, 332.3)):
        d = tmp_path / f"r{i}"
        d.mkdir()
        (d / "memory.json").write_text(json.dumps({"samples": [{"VmHWM": 200.0}, {"VmHWM": peak}]}))
        jevs.append(d)
    res = {"criteria": {"G2_jevbench": {"status": "PASS", "vmhwm_max_mb_run": 335.8}, "rss": {"status": "PENDING"}}}
    J.resolve_rss(res, jevs)
    rss = res["criteria"]["rss"]
    assert rss["vmhwm_b_mb"] == 332.3 and rss["vmhwm_max_mb_any"] == 335.8 and rss["status"] == "PASS"


def test_needle_visibility_follows_the_render_window():
    if not J.NEEDLE_SOURCE.exists():
        pytest.skip("calib-dev not present")
    assert len(J.needle_visible(None)) == 103  # 512 head-only (Fable C3)
    assert len(J.needle_visible({"max_positions": 1024})) == 160
    assert len(J.needle_visible({"select": True})) == 77
    assert J.needle_visible(None) <= J.needle_visible({"max_positions": 1024})


def test_needle_split_scores_visible_and_hidden_separately(tmp_path):
    gold = {it["id"]: it["gold"] for it in map(json.loads, open(J.NEEDLE_SUITE))}
    ids = sorted(gold)
    visible = frozenset(ids[:10])
    p = tmp_path / "preds.jsonl"
    p.write_text("".join(json.dumps({"id": i, "choice": gold[i] if i in visible else "__wrong__"}) + "\n"
                         for i in ids))
    s = J.needle_split([p, p], visible)
    assert s["visible"] == {"n": 10, "acc": 1.0, "accs": [1.0, 1.0]}
    assert s["hidden"]["n"] == len(ids) - 10 and s["hidden"]["acc"] == 0.0
    assert J.needle_split([tmp_path / "missing.jsonl"], visible) is None


def test_seed_max_rule_fails_on_one_collapsed_seed_and_travels_by_amendment():
    sums = [{"injection": {"error": e}} for e in (0.138, 0.250, 0.648, 0.362)]
    c = J.seed_max_criterion(sums, {"injection": 0.40})
    assert c["status"] == "FAIL" and c["over"] == {"injection": [0.648]}
    assert J.seed_max_criterion(sums[:2], {"injection": 0.40})["status"] == "PASS"
    out = J.apply_amendment([{"cid": "x", "cand": {}}], {"seed_max_error": {"injection": 0.40}})
    assert out[0]["cand"]["seed_max_error"] == {"injection": 0.40}
    assert "injection 0.648 > 0.40" in J.failed_reason({"criteria": {"G1_seed_max": c}})


def test_failed_reason_names_the_deciding_needle_clause():
    crit = {"G1_target": {"status": "FAIL", "slices": {"needle": {"delta": -0.024, "ci95": [-0.073, 0.028]}}}}
    assert "CI upper +0.028 not < 0" in J.failed_reason({"criteria": crit})
    crit["G1_target"]["slices"]["needle"] = {"delta": -0.005, "ci95": [-0.02, -0.001]}
    assert "inside the seed floor" in J.failed_reason({"criteria": crit})


def test_seed_floor_reports_the_baseline_only_floor_without_deciding_on_it():
    a, b = [0.760, 0.762, 0.761, 0.763], [0.70, 0.76, 0.80, 0.74]  # an unstable candidate widens the pooled floor
    c = J.seed_floor_criterion(a, b)
    assert c["floor_decides"] == "pooled" and c["floor_baseline_only"] < c["floor"]
    assert c["status"] == ("PASS" if c["acc_b"] >= c["threshold"] else "FAIL")
    assert c["would_pass_baseline_floor"] == (c["acc_b"] >= c["acc_a"] - c["floor_baseline_only"])
    assert "threshold" in J.failed_reason({"criteria": {"calib_dev": {**c, "status": "FAIL"}}})


def test_gate1_floor_report_names_where_the_baseline_floor_would_change_the_outcome():
    res = {"targets": ["needle"], "noise_floor": {"paws": 0.031, "needle": 0.02, "ood": 0.01},
           "gate1_summary_bs": [{"paws": {"error": e}, "needle": {"error": .55}, "ood": {"error": .3}}
                                for e in (.21, .21, .21, .33)],
           "criteria": {"G1_target": {"slices": {"needle": {"delta": -.08, "ci95": [-.13, -.04]}}},
                        "G1_others": {"worse": {}}}}
    base = {"paws": [.196, .235, .206, .197], "needle": [.63, .64, .63, .635], "ood": [.3, .3, .3, .3],
            "order": [0, 0, 0, 0]}
    r = J.gate1_floor_report(res, base)["slices"]
    assert set(r) == {"paws", "needle", "ood"} and r["needle"]["would_pass_baseline_floor"] is True
    assert r["ood"]["would_pass_baseline_floor"] is True
    assert r["paws"]["would_pass_baseline_floor"] in (True, "ci_not_recorded")


def test_rss_is_labelled_as_the_jevbench_path_and_the_replay_is_reported(tmp_path, monkeypatch):
    res = {"criteria": {"rss": {"status": "PASS", "vmhwm_b_mb": 303.7}}}
    J.label_rss(res, ["no-such-run"])
    assert "rss" not in res["criteria"] and res["criteria"]["rss_jevbench"]["status"] == "PASS"
    assert res["rss_replay"]["status"] == "PENDING"
    res = {"criteria": {}}
    J.label_rss(res, ["g14-kd-s0"])  # doc/runs/replay_512_g14.json (Fable C2)
    if res["rss_replay"]["status"] == "REPORTED":
        assert "deployed" in res["rss_replay"]["peak_hwm_mb_by_variant"]


def test_transfer_readings_bucket_jevbench_by_input_length(tmp_path):
    run = tmp_path / "jev"
    run.mkdir()
    rows = [{"correct": True, "usage": {"input_tokens": 50}}, {"correct": False, "usage": {"input_tokens": 300}},
            {"correct": True, "usage": {"input_tokens": 900}}, {"correct": False, "usage": {"input_tokens": 950}}]
    (run / "results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    px = tmp_path / "p.json"
    px.write_text(json.dumps({"score_by_family": {"multi_hop_long": .25, "extraction": .3}}))
    t = J.transfer_readings([px], [run])
    assert t["proxy"]["multi_hop_long"]["mean"] == .25
    assert t["jevbench_by_input_tokens"] == {"0-200": {"mean": 1.0, "runs": [1.0]},
                                             "200-400": {"mean": 0.0, "runs": [0.0]},
                                             "400-up": {"mean": 0.5, "runs": [0.5]}}


def test_probe_report_and_record_times(tmp_path):
    runs = [{"cid": "a", "probe": {"rule": "rollback", "rolled_back": True, "shipped_epoch": 4, "split": {
        "probe_items": 218}, "trace": [{"recall_at_95_benign": .9, "balanced_accuracy": .8}]}}, {"cid": "b"}]
    p = J.probe_report(runs)
    assert p["a"]["recall_by_epoch"] == [.9] and p["a"]["shipped_epoch"] == 4 and p["b"] is None
    assert J.probe_report([{"cid": "c"}]) is None
    run = tmp_path / "jev"
    run.mkdir()
    (run / "results.jsonl").write_text(json.dumps({"ts": 1792483621.45}) + "\n" + json.dumps({"ts": 1.79e9}) + "\n")
    t = J.record_times("research/v2-17m/generations/g16.amend.json", [run])
    assert t["first_jevbench_row"] == "2026-09-21T14:13:20Z"
    assert t["amendment_committed"] is None or t["amendment_committed"].startswith("2026-10-")


def test_two_recipes_that_differ_only_in_the_probe_rule_stay_apart():
    def run(cid, rule):
        return {"cid": cid, "status": "ok", "cand": {"recipe": f"r_{rule}", "train_file": "t.jsonl",
                                                       "probe": {"frac": 0.1, "rule": rule}}}
    g = J.group_recipes([run("a", "none"), run("b", "rollback"), run("c", "none")])
    assert {k: [x["cid"] for x in v] for k, v in g.items()} == {"r_none": ["a", "c"], "r_rollback": ["b"]}


def test_failed_reason_prints_the_anchor_numbers_and_rule():
    crit = {"G2_anchor": {"status": "FAIL", "delta": -0.0162, "ci95": [-0.0519, 0.0206],
                          "rule": "vs best-ever run (recipe mean): delta > -3.0 pt and CI lower bound > -6.5 pt"}}
    r = J.failed_reason({"criteria": crit})
    assert "JevBench anchor -1.6 pt CI [-5.2, +2.1]" in r and "delta > -3.0 pt" in r


def test_record_times_writes_the_amendment_commit_in_utc():
    t = J.record_times("research/v2-17m/generations/g16.amend.json", [])
    assert t["amendment_committed"] is None or t["amendment_committed"].endswith("Z")


def test_floor_report_marks_a_slice_the_ratchet_passed_by_ci():
    res = {"targets": [], "noise_floor": {"noise": 0.01},
           "gate1_summary_bs": [{"noise": {"error": e}} for e in (.10, .10, .11, .12)],
           "criteria": {"G1_others": {"status": "FAIL", "worse": {}}}}
    r = J.gate1_floor_report(res, {"noise": [.09, .09, .09, .09]})["slices"]
    assert r["noise"]["would_pass_baseline_floor"] == "passed_by_ci_pooled"


def test_floor_report_marks_a_slice_the_pooled_floor_width_passed():
    res = {"targets": [], "noise_floor": {"injection": 0.18},
           "gate1_summary_bs": [{"injection": {"error": e}} for e in (.20, .25, .52, .67)],
           "criteria": {"G1_others": {"status": "FAIL", "worse": {}}}}
    r = J.gate1_floor_report(res, {"injection": [.20, .22, .24, .45]})["slices"]
    assert r["injection"]["would_pass_baseline_floor"] == "passed_by_pooled_floor"


def test_kernel_ratchet_under_the_pre_repair_anchor_rule_is_not_reused():
    lo = J.jev_rule()
    crit = {"G2_jevbench": {"rule": lo}}
    assert J.rules_current({"criteria": crit})
    old = {**crit, "G2_anchor": {"rule": "vs best-ever run (recipe mean): CI lower bound > -9.0 pt"}}
    assert not J.rules_current({"criteria": old})
    rule = "vs best-ever run (recipe mean): delta > -3.0 pt and CI lower bound > -6.5 pt"
    new = {**crit, "G2_anchor": {"rule": rule}}
    assert J.rules_current({"criteria": new})


def test_trace_report_reads_each_block_and_calib_dev_by_epoch():
    rows = [{"epoch": e, "paws": {"accuracy": a}, "injection": {"accuracy": .9, "recall_at_95_benign": .8},
             "calib_dev": {"accuracy": c}} for e, a, c in ((1, .7, .75), (2, .8, .76))]
    runs = [{"cid": "a", "trace": {"blocks": ["injection", "paws"], "calib_dev": True, "trace": rows}}, {"cid": "b"}]
    t = J.trace_report(runs)
    assert t["a"]["paws"] == [.7, .8] and t["a"]["calib_dev"] == [.75, .76]
    assert t["a"]["injection_recall_at_95"] == [.8, .8] and t["b"] is None
    assert J.trace_report([{"cid": "c"}]) is None


def test_paws_split_reads_the_error_on_each_same_bag_half(tmp_path, monkeypatch):
    suite = tmp_path / "paws.jsonl"
    items = [{"id": f"p{i}", "gold": "true" if i % 2 else "false", "meta": {"same_bag_of_words": i < 4}}
             for i in range(8)]
    suite.write_text("".join(json.dumps(it) + "\n" for it in items))
    monkeypatch.setattr(J, "PAWS_SUITE", suite)
    pred = tmp_path / "preds.jsonl"
    pred.write_text("".join(json.dumps({"id": it["id"], "choice": "true"}) + "\n" for it in items))
    r = J.paws_split([pred])
    assert r["same_bag"] == {"n": 4, "error": 0.5, "errors": [0.5]} and r["different_bag"]["error"] == 0.5
    assert J.paws_split([tmp_path / "missing.jsonl"]) is None


def _inj(n=40):
    from mayaz.eval.gate1 import YES

    items = [{"id": f"i{k}", "benchmark": "injection", "group": f"g{k}", "gold": YES if k % 2 else "no",
              "meta": {"wording": k % 3}} for k in range(n)]

    def preds(sep):  # sep: how far attacks sit above benign items in P(yes)
        return {it["id"]: {"choice": it["gold"], "probs": {YES: (0.5 + sep if it["gold"] == YES else 0.5)
                                                          - 0.01 * (k % 7)}} for k, it in enumerate(items)}
    return items, preds


def test_mean_regression_fails_a_recipe_whose_mean_regresses_past_the_baseline_only_floor():
    items, preds = _inj()
    base = [preds(0.4)] * 3 + [preds(0.0)]  # g10-m1 has one collapsed seed of four
    c = J.mean_regression_criterion(items, base, [preds(0.0)] + [preds(0.4)] * 3, ["injection"], n_boot=50)
    assert c["status"] == "PASS"  # one collapse against the baseline's one: no recipe-level regression
    c = J.mean_regression_criterion(items, base, [preds(0.4)] * 2 + [preds(-0.1)] * 2, ["injection"], n_boot=50)
    v = c["slices"]["injection"]
    assert c["status"] == "FAIL" and v["floor_baseline_only"] == 0.01 and v["ci95"][0] > 0
    assert "recipe-mean regression injection" in J.failed_reason({"criteria": {"G1_mean_regression": c}})
    out = J.apply_amendment([{"cid": "x", "cand": {}}], {"mean_regression": {"slices": ["injection"]}})
    assert out[0]["cand"]["mean_regression"] == {"slices": ["injection"]}


def test_record_times_reads_the_first_busy_gpu_sample(tmp_path):
    csv = tmp_path / "gpu_util.csv"
    csv.write_text("timestamp, index, utilization.gpu [%], memory.used [MiB]\n"
                   "2026/10/24 20:53:33.100, 0, 0 %, 0 MiB\n2026/10/24 20:54:03.351, 0, 87 %, 4100 MiB\n")
    assert J.gpu_start(csv) == "2026-10-24T20:54:03Z"
    assert J.gpu_start(tmp_path / "missing.csv") is None
    t = J.record_times("research/v2-17m/generations/g20.amend.json", [], csv)
    assert t["first_gpu_use"] == "2026-10-24T20:54:03Z"
    assert t["amendment_committed"] is None or "amendment_before_gpu" in t


def test_baseline_readers_paws_hedging_and_target_arithmetic(tmp_path):
    # Fable G32-1 G3 / G8: the readings the Gen 1 records carried by hand, now computed by the judge
    import json as _j
    paws = [_j.loads(x) for x in open(J.PAWS_SUITE)][:4]
    preds = tmp_path / "p.jsonl"
    probs = [0.1, 0.5, 0.79, 0.95]
    preds.write_text("".join(_j.dumps({"id": it["id"], "probs": {"true": p, "false": 1 - p},
                                       "choice": "true" if p >= .5 else "false"}) + "\n"
                             for it, p in zip(paws, probs, strict=True)))
    h = J.paws_hedging(preds)
    assert h["share"] == 0.5 and h["yes_rate"] == 0.75 and h["n"] == 4
    run = tmp_path / "jev"
    run.mkdir()
    rows = [("easy-a-0", True), ("easy-b-0", False), ("original-c-0", True), ("hard-d-0", True)]
    (run / "results.jsonl").write_text("".join(_j.dumps({"task_id": t, "correct": c}) + "\n" for t, c in rows))
    assert J.jev_correct_by_split(run) == {"easy": 1, "original": 1, "hard": 1, "n": 4}
    t = J.target_arithmetic({"s0": run, "s1": run})
    assert t["correct_by_seed_easy_original_hard"]["s0"] == [1, 1, 1] and t["total_of_231"] == 3.0
    assert t["target_total"] == 135 and t["easy"] == pytest.approx(1 / 48)


def test_baseline_recipe_summary_uses_full_precision_and_counts_collapses():
    runs = {"a": {"calib_dev": 0.80913, "jevbench_accuracy": .48, "gate1_error": {"injection": .45, "paws": .1},
                  "injection_min_wording_recall": .36, "proxy_A": .6, "proxy_B": .62, "yesno_bal_acc": .65,
                  "rss_jevbench_peak_mb": 330.0},
            "b": {"calib_dev": 0.79316, "jevbench_accuracy": .47, "gate1_error": {"injection": .05, "paws": .12},
                  "injection_min_wording_recall": .94, "proxy_A": .58, "proxy_B": .60, "yesno_bal_acc": .64,
                  "rss_jevbench_peak_mb": 338.0}}
    s = J.recipe_summary(runs)
    assert s["calib_dev"] == pytest.approx((0.80913 + 0.79316) / 2)  # never from rounded run values
    assert s["calib_dev_se"] == pytest.approx(s["calib_dev_seed_sd"] / 2 ** 0.5)
    assert s["injection_collapses_over_40"] == 1 and s["injection_min_wording_recall_by_seed"] == [.36, .94]
    assert s["gate1_error"]["paws"] == pytest.approx(.11) and s["rss_jevbench_peak_mb"] == [330.0, 338.0]


def test_promotion_requires_two_pooled_se_on_the_selection_score():
    # roadmap 32M §1 (Fable G32-1 G3): recipe mean beats the incumbent by >= 2 x SE, SE = pooled seed SD / sqrt(4)
    base = [.600, .590, .610, .600]
    c = J.promotion_criterion(base, [.615, .605, .625, .615])  # +.015, pooled SD .00816 -> 2 x SE .00816
    assert c["status"] == "PASS" and c["se"] == pytest.approx(.0081650 / 2, rel=1e-3)
    assert c["threshold"] == pytest.approx(c["acc_a"] + 2 * c["se"])
    assert J.promotion_criterion(base, [.606, .596, .616, .606])["status"] == "FAIL"  # +.006 < 2 x SE
    assert J.promotion_criterion(base, [.62, None, .61, .6])["status"] == "MISSING"


def test_mean_delta_bound_on_gate1_slices():
    # Fable G32-1 G5: recipe-mean injection error not above the baseline's mean + an absolute margin
    base = {"injection": [.047, .022, .218, .297]}  # mean .146
    ok = [{"injection": {"error": e}} for e in (.10, .20, .15, .20)]  # mean .1625 <= .146 + .02
    bad = [{"injection": {"error": e}} for e in (.10, .30, .25, .20)]  # mean .2125
    assert J.mean_delta_criterion(base, ok, {"injection": .02})["status"] == "PASS"
    c = J.mean_delta_criterion(base, bad, {"injection": .02})
    assert c["status"] == "FAIL" and c["slices"]["injection"]["limit"] == pytest.approx(.146 + .02)
