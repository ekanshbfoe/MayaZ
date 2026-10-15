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


def _g(cid, seed, lr=1e-4, status="ok", calib=0.77, proxy=None, targets=("wide_k",), recipe=None):
    cand = {"cid": cid, "seed": seed, "head_seed": 1, "train_file": "train_h3.jsonl",
            "train": {"lr_encoder": lr, "epochs": 6}, "render": {}, "targets": list(targets)}
    if recipe:
        cand["recipe"] = recipe
    g = {"cid": cid, "status": status, "cand": cand, "calib_dev": {"accuracy": calib}}
    if proxy is not None:
        g["proxy_dev"] = {"accuracy": proxy}
    return g


def test_group_recipes_ignores_seeds_and_names_groups():
    gen = [_g("a-s0", 0, recipe="A"), _g("b-s0", 0, lr=2e-4, recipe="B"), _g("a-s1", 1, recipe="A"),
           _g("x", 2, status="crashed", recipe="A")]
    groups = J.group_recipes(gen)
    assert {k: [g["cid"] for g in v] for k, v in groups.items()} == {"A": ["a-s0", "a-s1"], "B": ["b-s0"]}


def test_calib_dev_criterion_is_mean_vs_mean_with_robust_floor():
    c = J.calib_dev_recipe([0.77, 0.76, 0.78, 0.77, 0.75], [0.76, 0.77, 0.765, 0.775])
    assert c["status"] == "PASS" and abs(c["acc_a"] - 0.766) < 1e-9
    assert J.calib_dev_recipe([0.77, 0.76, 0.78, 0.77, 0.75], [0.70, 0.71, 0.72, 0.70])["status"] == "FAIL"


def test_promotion_tie_break_never_uses_jevbench():
    passed = [{"recipe": "A", "proxy_dev": 0.60, "calib_dev": 0.78, "jevbench": 0.50},
              {"recipe": "B", "proxy_dev": 0.62, "calib_dev": 0.77, "jevbench": 0.40}]
    assert J.pick_recipe(passed)["recipe"] == "B"  # proxy-dev mean decides, JevBench ignored
    for p in passed:
        p["proxy_dev"] = None
    assert J.pick_recipe(passed)["recipe"] == "A"  # no proxy yet: calib-dev mean
