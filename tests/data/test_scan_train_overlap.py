import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("scan_train_overlap", ROOT / "scripts/scan_train_overlap.py")
sto = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sto)


def _text(i: int) -> str:
    return "\n".join(" ".join(f"w{i}x{j}y{k}" for k in range(8)) for j in range(4))


def test_scan_counts_exact_segment_and_near_per_block(tmp_path):
    p = tmp_path / "suite.jsonl"
    p.write_text(json.dumps({"state": _text(1)}) + "\n")
    sets = {"gate1": sto.index([p])}
    shared_line = _text(1).split("\n")[0]
    train = [{"state": _text(1), "meta": {"block": "base"}},  # exact (and segment, near)
             {"state": shared_line + "\n" + _text(9), "meta": {"block": "ood"}},  # one shared line only
             {"state": _text(5), "meta": {"block": "ood"}}]
    res = sto.scan(train, sets)
    g = res["sets"]["gate1"]
    assert g["by_block"]["base"] == {"exact": 1, "segment": 1, "near": 1}
    assert g["by_block"]["ood"]["segment"] == 1 and g["by_block"]["ood"]["exact"] == 0
    assert g["share_by_block"]["ood"]["segment"] == 0.5
    assert res["train_by_block"] == {"base": 1, "ood": 2}
