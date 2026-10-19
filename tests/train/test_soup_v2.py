"""scripts/soup_v2.py: greedy soup selected on proxy half A, reported on B; head alignment enforced; barrier test."""
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from mayaz.model.decision import MayaZ
from mayaz.model.encoder import tiny_config
from mayaz.train.loop import save_checkpoint

if not (Path(__file__).resolve().parents[2] / "scripts/soup_v2.py").exists():  # the slim Kaggle code package
    pytest.skip("soup_v2 not shipped", allow_module_level=True)
_spec = importlib.util.spec_from_file_location("soup_v2", Path(__file__).resolve().parents[2] / "scripts/soup_v2.py")
soup = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(soup)

ROOT = Path(__file__).resolve().parents[2]


def _proxy(tmp_path: Path) -> Path:
    d = tmp_path / "proxy"
    d.mkdir(exist_ok=True)
    items = [json.loads(x) for x in (ROOT / "tests/fixtures/items.jsonl").read_text().splitlines()]
    for h, xs in (("A", items[:8]), ("B", items[8:14])):
        (d / f"proxy_dev_{h}.jsonl").write_text("".join(
            json.dumps({**it, "meta": {**it.get("meta", {}), "family": "f", "half": h}}) + "\n" for it in xs))
    return d


def _ckpts(tmp_path: Path, head_seeds: list[int | None]) -> list[str]:
    paths = []
    for s, hs in enumerate(head_seeds):
        torch.manual_seed(100 + s)
        p = tmp_path / f"c{s}.pt"
        cand = {"cid": f"c{s}", "seed": s} | ({"head_seed": hs} if hs is not None else {})
        save_checkpoint(MayaZ(tiny_config()), p, cand=cand)
        paths.append(str(p))
    return paths


def _run(*args):
    return subprocess.run([sys.executable, str(ROOT / "scripts/soup_v2.py"), *map(str, args)], capture_output=True,
                          text=True, env={"PYTHONPATH": str(ROOT / "src")}, timeout=600)


def test_soup_selects_on_half_a_and_reports_half_b(tmp_path):
    out = tmp_path / "soup"
    r = _run(*_ckpts(tmp_path, [7, 7, 7]), "--proxy", _proxy(tmp_path), "--out", out, "--device", "cpu")
    assert r.returncode == 0, r.stderr[-3000:]
    s = json.loads((out / "soup.json").read_text())
    assert 1 <= len(s["kept"]) <= 3 and s["selection"] == "proxy half A" and "soup_proxy_B" in s
    assert s["head_seed"] == 7 and (out / "soup.pt").exists()


def test_soup_refuses_unaligned_heads(tmp_path):
    r = _run(*_ckpts(tmp_path, [7, 8]), "--proxy", _proxy(tmp_path), "--out", tmp_path / "s", "--device", "cpu")
    assert r.returncode != 0 and "head_seed" in r.stderr
    r = _run(*_ckpts(tmp_path, [None, None]), "--proxy", _proxy(tmp_path), "--out", tmp_path / "s",
             "--device", "cpu")
    assert r.returncode != 0 and "head_seed" in r.stderr


def test_barrier_mode_reports_the_interpolation_curve(tmp_path):
    out = tmp_path / "b"
    r = _run(*_ckpts(tmp_path, [None, None]), "--proxy", _proxy(tmp_path), "--out", out, "--device", "cpu",
             "--barrier")
    assert r.returncode == 0, r.stderr[-3000:]
    b = json.loads((out / "barrier.json").read_text())
    assert [p["alpha"] for p in b["curve"]] == [0.0, 0.25, 0.5, 0.75, 1.0] and "barrier" in b


def test_soup_v2_never_reads_calib_holdout_test_or_jevbench():
    src = (ROOT / "scripts/soup_v2.py").read_text()
    for banned in ("calib_dev", "holdout", "test.jsonl", "jevbench"):
        assert banned not in src


def test_chord_barrier_is_the_drop_below_the_straight_line_not_the_endpoint_gap():
    items = [{"id": str(i), "meta": {"family": "intent"}} for i in range(4)]
    curve = [{"alpha": a, "proxy_A": s} for a, s in ((0.0, 1.0), (0.25, 0.75), (0.5, 0.5), (0.75, 0.0), (1.0, 0.0))]
    correct = [dict(zip("0123", v, strict=True)) for v in
               ((1, 1, 1, 1), (1, 1, 1, 0), (1, 1, 0, 0), (0, 0, 0, 0), (0, 0, 0, 0))]
    b = soup.chord_barrier(items, curve, correct)
    assert b["alpha"] == 0.75 and abs(b["barrier"] - 0.25) < 1e-9  # mean(ends) - min(interior) would read 0.5
    assert b["n_items"] == 4 and b["se"] == 0.0  # every item drops by the same 0.25
