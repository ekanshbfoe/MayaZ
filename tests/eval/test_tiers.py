"""Fable audit G32-1 G7: per-tier defaults in the stagers and the judge never fall back to the 17M baseline."""
import importlib.util
import json
from pathlib import Path

import pytest

from mayaz.tiers import check_best_tier, research_dir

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
