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


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        self.t += 1.0
        return self.t


def test_consume_streams_every_result_and_stops_at_the_deadline(tmp_path):
    rows = ({"id": f"i{n}"} for n in range(100))
    path = tmp_path / "preds.jsonl"
    with open(path, "w") as f:
        res, finished = ev.consume(rows, 100, f, deadline=21.0, tier="t", clock=Clock())
    assert not finished and 0 < len(res) < 100
    assert [line for line in path.read_text().splitlines()] == [f'{{"id": "i{n}"}}' for n in range(len(res))]


def test_consume_without_a_deadline_finishes():
    import io
    res, finished = ev.consume(({"id": str(n)} for n in range(10)), 10, io.StringIO(), 0.0, "t", clock=Clock())
    assert finished and len(res) == 10


def test_continuation_skips_items_scored_by_earlier_parts(tmp_path):
    (tmp_path / "e2" / "preds").mkdir(parents=True)
    (tmp_path / "e2" / "preds" / "preds_mayaz-68m_s0.jsonl").write_text('{"id": "a"}\n{"id": "b"}\n')
    (tmp_path / "e2c1" / "preds").mkdir(parents=True)
    (tmp_path / "e2c1" / "preds" / "preds_mayaz-68m_s0_p1.jsonl").write_text('{"id": "c"}\n')
    (tmp_path / "e2c1" / "preds" / "preds_mayaz-68m_s1_p1.jsonl").write_text('{"id": "z"}\n')
    dirs = [str(tmp_path / "e2" / "preds"), str(tmp_path / "e2c1" / "preds")]
    assert ev.done_ids(dirs, "mayaz-68m", 0) == {"a", "b", "c"}
    assert ev.suffix(0, 0) == "s0" and ev.suffix(0, 2) == "s0_p2"


def test_stager_continuation_attaches_every_earlier_part():
    spec = importlib.util.spec_from_file_location("stage", ROOT / "scripts" / "kaggle_stage_v2diag.py")
    st = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(st)
    name, job = st.continuation("e2:2")
    assert name == "e2c2" and job["part"] == 2 and job["budget_s"] == 11 * 3600
    assert job["kernels"] == [st.K0, f"{st.USER}/mayaz-v2diag-e2", f"{st.USER}/mayaz-v2diag-e2c1"]
