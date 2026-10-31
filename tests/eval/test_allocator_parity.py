"""scripts/allocator_parity.py: the deployed allocator and ONNX Runtime arena policy P1 give the same logits."""
import importlib.util
from pathlib import Path

import torch

from mayaz.export.onnx import export_onnx
from mayaz.model.decision import MayaZ
from mayaz.model.encoder import tiny_config
from mayaz.model.render import RenderConfig, TextEncoder
from tests.conftest import load_jsonl

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("allocator_parity", ROOT / "scripts/allocator_parity.py")
AP = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(AP)


def test_sessions_compare_identical_on_fixtures(tmp_path, monkeypatch):
    torch.manual_seed(0)
    items = load_jsonl(ROOT / "tests/fixtures/items.jsonl")
    export_onnx(MayaZ(tiny_config()).eval(), tmp_path / "m.onnx", next(i for i in items if len(i["options"]) >= 3))
    off, p1 = AP.sessions(tmp_path / "m.onnx", monkeypatch.setenv)
    assert off.allocator == "off" and p1.allocator == "p1"
    s = AP.compare(items, TextEncoder(), RenderConfig(), off, p1)
    assert s["n"] == len(items) and s["argmax_agreement"] == 1.0 and s["max_abs_dlogit"] == 0.0
    assert s["exact_fraction"] == 1.0
