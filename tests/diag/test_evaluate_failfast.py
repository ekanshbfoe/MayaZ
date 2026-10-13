"""V2 diagnostic evaluator: a release path that does not hold the tier must stop the job, never loop."""
import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("v2diag_evaluate", ROOT / "scripts" / "v2diag_evaluate.py")
ev = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ev)

ITEM = {"id": "x", "type": "choice", "state": "s", "question": "q",
        "options": [{"key": "a", "description": None}, {"key": "b", "description": None}]}


def test_tier_files_names_the_missing_files(tmp_path):
    # the E1 bug: the tier folder passed as the release root, so the tier name was appended twice
    (tmp_path / "mayaz-17m").mkdir()
    (tmp_path / "mayaz-17m" / "tokenizer.json").write_text("{}")
    with pytest.raises(FileNotFoundError, match="mayaz_fp32.onnx"):
        ev.tier_files(str(tmp_path / "mayaz-17m"), "mayaz-17m")


def test_preflight_exits_1_on_a_bad_release(tmp_path):
    with pytest.raises(SystemExit) as e:
        ev.preflight(str(tmp_path), ["mayaz-17m"], ITEM)
    assert e.value.code == 1


def test_worker_with_failed_init_raises_on_every_item(tmp_path):
    ev._init(str(tmp_path), "mayaz-17m")
    with pytest.raises(RuntimeError, match="failed to load"):
        ev._score(ITEM)
