"""scripts/build_memcurve.py: microbench cells -> the memcurve.json the server's dynamic token cap reads."""
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("build_memcurve", ROOT / "scripts/build_memcurve.py")
BM = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(BM)


def _bench(path, cells):
    path.write_text(json.dumps({"cells": cells}))
    return path


def test_points_take_the_worst_cell_per_length_and_refuse_mixed_allocators(tmp_path):
    c = lambda n, hwm, rss=230.0, alloc="p1": {"seq_len": n, "vmhwm_mb": hwm,  # noqa: E731
                                               "vmrss_end_mb": rss, "allocator": alloc}
    a = _bench(tmp_path / "a.json", [c(128, 260.0), c(1536, 300.0), {"positions": 9, "error": "x"}])
    b = _bench(tmp_path / "b.json", [c(128, 262.0, 228.0), c(1536, 299.0, 200.0)])
    model = tmp_path / "m.onnx"
    model.write_bytes(b"x" * 10)
    out = BM.build([a, b], model)
    assert out["graph_size_bytes"] == 10 and out["allocator"] == "p1" and out["rss_ref_mb"] == 228.0
    assert out["points"] == [[128, 262.0 * 2**20], [1536, 300.0 * 2**20]] and out["errors"] == 1
    _bench(b, [c(128, 262.0, alloc="off")])
    with pytest.raises(SystemExit, match="allocator"):
        BM.build([a, b], model)
