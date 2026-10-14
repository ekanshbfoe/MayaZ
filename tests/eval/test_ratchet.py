"""scripts/ratchet.py: criterion logic."""
import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("ratchet", ROOT / "scripts" / "ratchet.py")
R = importlib.util.module_from_spec(spec)
spec.loader.exec_module(R)


def _b(delta, lo, hi, eb=0.1):
    return {"error_a": eb - delta, "error_b": eb, "delta": delta, "ci95": [lo, hi]}


def test_target_must_improve_beyond_floor():
    boot = {"paws": _b(-0.05, -0.08, -0.02), "condaqa": _b(0.0, -0.01, 0.01), "order": _b(0, 0, 0, eb=0)}
    c = R.judge_gate1(boot, ["paws"], {"paws": 0.02})
    assert c["G1_target"]["status"] == "PASS" and c["G1_others"]["status"] == "PASS" and c["order"]["status"] == "PASS"
    c = R.judge_gate1(boot, ["paws"], {"paws": 0.06})
    assert c["G1_target"]["status"] == "FAIL"


def test_other_slice_regression_fails():
    boot = {"paws": _b(-0.05, -0.08, -0.02), "noise": _b(0.04, 0.01, 0.07), "order": _b(0, 0, 0, eb=0)}
    assert R.judge_gate1(boot, ["paws"], {})["G1_others"]["status"] == "FAIL"


def test_order_flip_fails():
    boot = {"paws": _b(-0.05, -0.08, -0.02), "order": _b(0.01, 0, 0.02, eb=0.01)}
    assert R.judge_gate1(boot, ["paws"], {})["order"]["status"] == "FAIL"


def test_bench_rss_and_latency():
    a = {"mem_after_all": {"VmHWM": 240}, "latency_all": {"p50_ms": 600, "p95_ms": 2200}}
    b = {"mem_after_all": {"VmHWM": 250}, "latency_all": {"p50_ms": 640, "p95_ms": 2300}}
    r = R.judge_bench(a, b, 260)
    assert r["rss"]["status"] == "PASS" and r["latency"]["status"] == "PASS"
    b["latency_all"]["p50_ms"] = 700
    assert R.judge_bench(a, b, None)["latency"]["status"] == "FAIL"
    b["mem_after_all"]["VmHWM"] = 430
    assert R.judge_bench(a, b, None)["rss"]["status"] == "FAIL"


def test_verdict_pending_is_not_pass():
    assert R.verdict({"x": {"status": "PASS"}, "y": {"status": "PENDING"}}) == "PENDING"
    assert R.verdict({"x": {"status": "FAIL"}, "y": {"status": "PENDING"}}) == "FAIL"
