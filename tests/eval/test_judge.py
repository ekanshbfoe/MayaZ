"""scripts/v2_judge_generation.py: helpers (archiving must never keep a corrupt or placeholder weight file)."""
import importlib.util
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
    path.write_text(json.dumps({"score": score_a, "score_by_half": {"A": score_a, "B": score_a}}))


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
