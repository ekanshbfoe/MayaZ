"""Fable audit G32-1 G7: per-tier defaults in the stagers and the judge never fall back to the 17M baseline."""
import importlib.util
import json
from pathlib import Path

import pytest

from mayaz.tiers import check_best_tier, check_proxy_scores, proxy_set, research_dir

ROOT = Path(__file__).resolve().parents[2]


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_research_dir_per_tier_and_unknown_tier_is_loud():
    assert research_dir("mayaz-17m") == "research/v2-17m" and research_dir("mayaz-32m") == "research/v2-32m"
    with pytest.raises(ValueError, match="mayaz-68m"):
        research_dir("mayaz-68m")


def test_best_tier_check_refuses_cross_tier_baselines():
    b17 = json.loads((ROOT / "research/v2-17m/best.json").read_text())
    b32 = json.loads((ROOT / "research/v2-32m/best.json").read_text())
    check_best_tier(b17, "mayaz-17m")  # 17M records carry no "tier"
    check_best_tier(b32, "mayaz-32m")
    with pytest.raises(ValueError, match="mayaz-17m baseline"):
        check_best_tier(b17, "mayaz-32m")
    with pytest.raises(ValueError, match="mayaz-32m baseline"):
        check_best_tier(b32, "mayaz-17m")


def test_stage_best_refuses_a_17m_baseline_for_a_32m_generation(tmp_path):
    gen = _load("kaggle_stage_v2gen")
    b17 = json.loads((ROOT / "research/v2-17m/best.json").read_text())
    with pytest.raises(ValueError, match="tier is mayaz-32m"):
        gen.stage_best(tmp_path, b17, ROOT / "research/v2-17m/noise_floor.json", "mayaz-32m")
    assert not (tmp_path / "code/best").exists()


def test_cpujob_model_ids_name_their_kernel_above_17m():
    cj = _load("kaggle_stage_cpujob")
    assert cj.model_kernel("g20-nodrop-s4") == ("g20-nodrop-s4", "oceanhave/mayaz-v2-gen-g20")
    cj.TIER = "mayaz-32m"
    assert cj.model_kernel("g32-1c/g32-1-lr12e5-s2") == ("g32-1-lr12e5-s2", "oceanhave/mayaz-v2-gen-g32-1c")
    with pytest.raises(SystemExit, match="<gen>/<cid>"):
        cj.model_kernel("g32-1-lr12e5-s2")
    job, kernels = cj.yesno_job(["g32-1c/g32-1-lr12e5-s2"])
    assert job["models"] == {"g32-1-lr12e5-s2": "**/gen/cands/g32-1-lr12e5-s2/mayaz-32m/mayaz_fp32.onnx"}
    assert kernels == {"oceanhave/mayaz-v2-gen-g32-1c"}


def test_proxy_set_per_tier_and_cross_tier_scores_are_refused():
    # Fable G32-1 G1: a 32M recipe is selected on proxy-dev-32, never on the 17M proxy dev set
    assert proxy_set("mayaz-17m")["dir"] == "data/proxy_dev" and proxy_set("mayaz-17m")["prefix"] == "proxy_dev"
    p32 = proxy_set("mayaz-32m")
    assert p32["dir"] == "data/mayaz_v2_32m" and p32["prefix"] == "proxy_dev_32" and p32["id_prefix"] == "proxy32/"
    s17 = {"n": 2, "correct": {"proxy/intent/x/1": 1, "proxy/routing/y/2": 0}}
    s32 = {"n": 2, "correct": {"proxy32/intent/x/1": 1, "proxy32/routing/api_bank/f/2": 0}}
    check_proxy_scores(s17, "mayaz-17m")
    check_proxy_scores(s32, "mayaz-32m")
    with pytest.raises(ValueError, match="17M proxy dev set"):
        check_proxy_scores(s17, "mayaz-32m")
    with pytest.raises(ValueError, match="proxy-dev-32"):
        check_proxy_scores(s32, "mayaz-17m")


def test_32m_baseline_seeds_carry_proxy_dev_32_scores():
    b32 = json.loads((ROOT / "research/v2-32m/best.json").read_text())
    for s in b32["seeds"]:
        assert set(s["proxy_dev_32"]) == {"A", "B"} and s["proxy"].startswith("runs/proxy32_scores/")


def test_32m_judge_refuses_17m_proxy_scores(tmp_path, monkeypatch):
    monkeypatch.setenv("MAYAZ_TIER", "mayaz-32m")
    judge = _load("v2_judge_generation")
    assert judge.PROXY["prefix"] == "proxy_dev_32"
    f = tmp_path / "run.json"
    f.write_text(json.dumps({"score_by_half": {"A": .6}, "correct": {"proxy/intent/x/1": 1}}))
    with pytest.raises(ValueError, match="17M proxy dev set"):
        judge.selection_a(f, [], [])
    f.write_text(json.dumps({"score_by_half": {"A": .6}, "correct": {"proxy32/intent/x/1": 1}}))
    assert judge.selection_a(f, [], []) == .6


def test_gen_kernel_scores_32m_runs_on_proxy_dev_32():
    gen = _load("kaggle_stage_v2gen")
    assert gen.proxy_job("mayaz-17m") == {}  # the code package's proxy/, as before
    j = gen.proxy_job("mayaz-32m")
    assert j["proxy"] == {"glob": "**/proxy/proxy_dev_32_A.jsonl", "prefix": "proxy_dev_32"}
    assert j["datasets"] == ["mayaz-proxy-dev-32"]


def test_32m_selection_drops_multi_hop_when_the_mix_holds_musique32(monkeypatch):
    # proxy-dev-32's multi-hop items are 2WikiMultihopQA (reserved) rendered by the MuSiQue generator, the layout the
    # musique32 block trains on (Fable Phase 1 audit P1-2): that block drops the family at 32M; the 17M proxy
    # (MuSiQue multi-hop) still drops on its own block name
    monkeypatch.setenv("MAYAZ_TIER", "mayaz-32m")
    assert _load("v2_judge_generation").excluded_families([["base"], ["base", "musique"]]) == []
    assert _load("v2_judge_generation").excluded_families([["base"], ["base", "musique32"]]) == ["multi_hop_long"]
    monkeypatch.setenv("MAYAZ_TIER", "mayaz-17m")
    assert _load("v2_judge_generation").excluded_families([["base"], ["base", "musique"]]) == ["multi_hop_long"]
