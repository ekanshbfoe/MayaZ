"""Family K1: the teacher-logits script runs end to end on CPU with the tiny config (in-sample + 2 cross-fit halves)."""
import json
import shutil
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path

import torch

from mayaz.model.decision import MayaZ
from mayaz.model.encoder import tiny_config

ROOT = Path(__file__).resolve().parents[2]


def test_teacher_logits_cpu(tmp_path):
    data = tmp_path / "v1"
    data.mkdir()
    fixtures = ROOT / "tests" / "fixtures" / "items.jsonl"
    shutil.copy(fixtures, data / "train.jsonl")
    lines = fixtures.read_text().splitlines()
    (data / "calib_dev.jsonl").write_text("\n".join(lines[:6]) + "\n")
    m = MayaZ(tiny_config())
    torch.save({"model": m.state_dict(), "enc_cfg": asdict(m.enc_cfg), "head_cfg": asdict(m.head_cfg)},
               tmp_path / "ckpt_1.pt")
    out = tmp_path / "out"
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "teacher_logits.py"), "--data", str(data),
                        "--teacher", str(tmp_path / "ckpt_1.pt"), "--backbone", "tiny", "--out", str(out),
                        "--device", "cpu", "--max-steps", "2"], capture_output=True, text=True,
                       env={"PYTHONPATH": str(ROOT / "src")}, timeout=600)
    assert r.returncode == 0, r.stderr[-3000:]
    ids = [json.loads(x)["id"] for x in lines]
    for name in ("teacher_logits_in.jsonl", "teacher_logits_cf.jsonl"):
        rows = [json.loads(x) for x in (out / name).read_text().splitlines()]
        assert sorted(r["id"] for r in rows) == sorted(ids)  # every item exactly once
        assert all(len(r["keys"]) == len(r["logits"]) and max(r["logits"]) <= 1e-4 for r in rows)  # log-softmax
    assert not list(out.glob("half_*/ckpt_*.pt"))
    s = json.loads((out / "summary.json").read_text())
    assert [h["half"] for h in s["cf"]] == [0, 1] and sum(h["heldout"] for h in s["cf"]) == len(ids)


def test_teacher_logits_never_touches_test_split():
    src = (ROOT / "scripts" / "teacher_logits.py").read_text()
    assert "test.jsonl" not in src and "calib_holdout" not in src
