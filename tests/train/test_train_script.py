"""M3.2: the training CLI runs end to end on CPU for 5 steps with the tiny config, and never reads test data."""
import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def test_train_script_cpu_5_steps(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    fixtures = ROOT / "tests" / "fixtures" / "items.jsonl"
    shutil.copy(fixtures, data / "train.jsonl")
    lines = fixtures.read_text().splitlines()
    (data / "calib.jsonl").write_text("\n".join(lines[:6]) + "\n")
    out = tmp_path / "run"
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "train.py"), "--data", str(data), "--backbone", "tiny",
                        "--out", str(out), "--device", "cpu", "--max-steps", "5", "--step-samples", "4",
                        "--eval-every", "8"], capture_output=True, text=True, env={"PYTHONPATH": str(ROOT / "src")},
                       timeout=600)
    assert r.returncode == 0, r.stderr[-3000:]
    s = json.loads((out / "summary.json").read_text())
    assert s["steps"] == 5 and s["samples"] == 20
    assert [c["samples"] for c in s["curve"]] == [8, 16, 20]
    assert (out / "ckpt_20.pt").exists() and (out / "metrics.json").exists()
    assert len((out / "val_predictions.jsonl").read_text().splitlines()) == 6
    assert isinstance(json.loads((out / "failing_cases.json").read_text()), list)


def test_train_script_never_touches_test_split():
    src = (ROOT / "scripts" / "train.py").read_text()
    assert "test.jsonl" not in src.replace("never test/", "") and '"eval"' not in src
