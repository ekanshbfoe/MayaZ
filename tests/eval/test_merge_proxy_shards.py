"""scripts/merge_proxy_shards.py: refuses missing, duplicate or stale shard scores."""
import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("merge_proxy_shards", ROOT / "scripts/merge_proxy_shards.py")
MS = importlib.util.module_from_spec(spec)
spec.loader.exec_module(MS)


def _score(d: Path, name: str, ids, half=True):
    d.mkdir(parents=True, exist_ok=True)
    s = {"correct": {i: 1 for i in ids}} | ({"score_by_half": {"A": 1.0}} if half else {})
    (d / f"{name}.json").write_text(json.dumps(s))


def test_merge_accepts_complete_shards_and_refuses_bad_ones(tmp_path):
    ids = {"x", "y"}
    shards = {"u/k-s0": ["m0", "m1"], "u/k-s1": ["m2"]}
    _score(tmp_path / "k-s0/proxy_scores", "m0", ids)
    _score(tmp_path / "k-s0/proxy_scores", "m1", ids)
    _score(tmp_path / "k-s1/proxy_scores", "m2", ids)
    found, errors = MS.check(shards, tmp_path, ids)
    assert not errors and set(found) == {"m0", "m1", "m2"}
    _score(tmp_path / "k-s1/proxy_scores", "m2", {"x"})  # stale proxy version
    assert any("different items" in e for e in MS.check(shards, tmp_path, ids)[1])
    _score(tmp_path / "k-s1/proxy_scores", "m2", ids, half=False)  # old scorer
    assert any("selection score" in e for e in MS.check(shards, tmp_path, ids)[1])
    assert any("not scored" in e for e in MS.check({**shards, "u/k-s1": ["m2", "m3"]}, tmp_path, ids)[1])
    _score(tmp_path / "k-s1/proxy_scores", "m2", ids)
    _score(tmp_path / "k-s1/proxy_scores", "m0", ids)
    assert any("two shards" in e for e in MS.check({**shards, "u/k-s1": ["m2", "m0"]}, tmp_path, ids)[1])
