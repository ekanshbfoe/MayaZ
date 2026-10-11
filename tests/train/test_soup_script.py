"""V2.7: greedy soup CLI on CPU with tiny checkpoints; never reads calib_holdout or test."""
import json
import subprocess
import sys
from pathlib import Path

import torch

from mayaz.model.decision import MayaZ
from mayaz.model.encoder import tiny_config
from mayaz.train.loop import save_checkpoint

ROOT = Path(__file__).resolve().parents[2]


def test_soup_cli(tmp_path):
    lines = (ROOT / "tests/fixtures/items.jsonl").read_text().splitlines()
    (tmp_path / "calib_dev.jsonl").write_text("\n".join(lines[:6]) + "\n")
    paths = []
    for s in range(3):
        torch.manual_seed(s)
        p = tmp_path / f"c{s}.pt"
        save_checkpoint(MayaZ(tiny_config()), p)
        paths.append(str(p))
    r = subprocess.run([sys.executable, str(ROOT / "scripts/soup.py"), *paths, "--data", str(tmp_path), "--out",
                        str(tmp_path / "soup"), "--device", "cpu"], capture_output=True, text=True,
                       env={"PYTHONPATH": str(ROOT / "src")}, timeout=600)
    assert r.returncode == 0, r.stderr[-3000:]
    s = json.loads((tmp_path / "soup" / "soup.json").read_text())
    assert 1 <= len(s["kept"]) <= 3 and len(s["ingredients"]) == 3
    assert s["params"] == sum(p.numel() for p in MayaZ(tiny_config()).parameters())


def test_soup_never_touches_holdout_or_test():
    src = (ROOT / "scripts/soup.py").read_text()
    assert "holdout" not in src and "test.jsonl" not in src
