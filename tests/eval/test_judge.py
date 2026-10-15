"""scripts/v2_judge_generation.py: helpers (archiving must never keep a corrupt or placeholder weight file)."""
import importlib.util
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("v2_judge", ROOT / "scripts" / "v2_judge_generation.py")
J = importlib.util.module_from_spec(spec)
spec.loader.exec_module(J)

HTML_502 = b"<html><head><title>502 Server Error</title></head><body>temporary error</body></html>"


def test_valid_ckpt_rejects_html_error_page_and_accepts_zip(tmp_path):
    bad = tmp_path / "ckpt.pt"
    bad.write_bytes(HTML_502)
    assert not J.valid_weight(bad)
    good = tmp_path / "good.pt"
    with zipfile.ZipFile(good, "w") as z:
        z.writestr("archive/data.pkl", bytes(range(256)) * 16)  # a real checkpoint is tens of MB
    assert J.valid_weight(good)
    assert not J.valid_weight(tmp_path / "missing.pt")


def test_valid_onnx_rejects_html_error_page(tmp_path):
    bad = tmp_path / "mayaz_fp32.onnx"
    bad.write_bytes(HTML_502)
    assert not J.valid_weight(bad)
