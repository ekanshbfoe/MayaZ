"""scripts/merge_gen_kernels.py: two kernels' outputs become one run folder; nothing is overwritten silently."""
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("merge_gen_kernels", ROOT / "scripts/merge_gen_kernels.py")
MG = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(MG)


def _kernel(d: Path, cids, util):
    (d / "gen").mkdir(parents=True)
    (d / "gen/generation.json").write_text(json.dumps([{"cid": c} for c in cids]))
    (d / "gpu_util.csv").write_text(util)
    for c in cids:
        (d / "proxy").mkdir(exist_ok=True)
        (d / f"proxy/{c}.json").write_text(json.dumps({"name": c}))


def test_merge_keeps_both_kernels_bookkeeping_and_every_candidate(tmp_path):
    _kernel(tmp_path / "a", ["s0", "s1"], "t,u\n1,2\n")
    _kernel(tmp_path / "b", ["s2", "s3"], "t,u\n3,4\n")
    assert MG.merge(tmp_path / "a", tmp_path / "b", tmp_path / "m") == ["s0", "s1", "s2", "s3"]
    m = tmp_path / "m"
    assert (m / "gpu_util.csv").read_text() == "t,u\n1,2\n3,4\n"
    assert (m / "gpu_util_b.csv").read_text().endswith("3,4\n")
    assert sorted(p.name for p in (m / "proxy").iterdir()) == [f"s{i}.json" for i in range(4)]


def test_merge_refuses_a_repeated_candidate_or_a_differing_candidate_file(tmp_path):
    _kernel(tmp_path / "a", ["s0"], "x\n")
    _kernel(tmp_path / "b", ["s0"], "x\n")
    with pytest.raises(SystemExit, match="repeated"):
        MG.merge(tmp_path / "a", tmp_path / "b", tmp_path / "m")
    (tmp_path / "b/proxy/s0.json").write_text("{}")
    with pytest.raises(SystemExit, match="conflict"):
        MG.merge(tmp_path / "a", tmp_path / "b", tmp_path / "m2")
