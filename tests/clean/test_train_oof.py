"""V2.2: the out-of-fold CLI runs on CPU with the tiny config; every train item and probe is predicted exactly
once, by the fold model that did not train on it; test data is never read."""
import json
import subprocess
import sys
from pathlib import Path

from mayaz.data.split import assign_fold

ROOT = Path(__file__).resolve().parents[2]


def test_train_oof_cpu_tiny(tmp_path):
    items = [json.loads(line) for line in (ROOT / "tests/fixtures/items.jsonl").read_text().splitlines()]
    data = tmp_path / "data"
    data.mkdir()
    (data / "train.jsonl").write_text("".join(json.dumps(x) + "\n" for x in items))
    (data / "calib_dev.jsonl").write_text("".join(json.dumps(x) + "\n" for x in items[:4]))
    probes = []
    for x in items[:8]:
        p = dict(x, id=x["meta"]["row_id"] + "#probe", meta=dict(x["meta"], n_full=len(x["options"])))
        probes.append(p)
    (data / "oof_probe.jsonl").write_text("".join(json.dumps(x) + "\n" for x in probes))
    out = tmp_path / "oof"
    r = subprocess.run([sys.executable, str(ROOT / "scripts/train_oof.py"), "--data", str(data), "--backbone", "tiny",
                        "--out", str(out), "--device", "cpu", "--folds", "2", "--max-steps", "2",
                        "--step-samples", "4"],
                       capture_output=True, text=True, env={"PYTHONPATH": str(ROOT / "src")}, timeout=600)
    assert r.returncode == 0, r.stderr[-3000:]
    oof = [json.loads(line) for line in (out / "oof_items.jsonl").read_text().splitlines()]
    assert sorted(x["id"] for x in oof) == sorted(x["id"] for x in items)
    by_id = {x["id"]: x for x in items}
    assert all(x["fold"] == assign_fold(by_id[x["id"]]["group"], 2) for x in oof)
    rows = [json.loads(line) for line in (out / "oof_rows.jsonl").read_text().splitlines()]
    assert sorted(x["row_id"] for x in rows) == sorted(p["meta"]["row_id"] for p in probes)
    assert all(abs(sum(x["pred"]) - 1) < 1e-4 and len(x["pred"]) == len(x["keys"]) for x in rows)
    s = json.loads((out / "summary.json").read_text())
    assert [f["fold"] for f in s["folds"]] == [0, 1]
    assert (out / "fold_0" / "metrics.json").exists()


def test_train_oof_never_touches_test_split():
    src = (ROOT / "scripts/train_oof.py").read_text()
    assert "test.jsonl" not in src and "calib_holdout" not in src and '"eval"' not in src
