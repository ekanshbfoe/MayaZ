import importlib.util
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("replay_server", ROOT / "scripts/replay_server.py")
rs = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rs)


def test_requests_cover_every_shape_and_respect_the_server_limits():
    base = rs.shapes()
    assert len(base) == 32 and {s["k"] for s in base} == {2, 5, 20, 64}
    pool = [f"line {i} " * 20 for i in range(50)]
    rng = np.random.default_rng(0)
    for s in base:
        r = rs.request(s, pool, rng)
        assert len(r["state"]) == s["chars"] and len(r["options"]) == s["k"]
        assert len({o["key"] for o in r["options"]}) == s["k"]
        assert all(o["description"] is None or len(o["description"]) <= 500 for o in r["options"])


def test_orders_are_permutations_and_the_first_two_are_ascending_and_descending():
    base = rs.shapes()
    o = rs.orders(4, base)
    assert list(o)[:2] == ["ascending", "descending"] and o["descending"] == o["ascending"][::-1]
    assert all(sorted(v) == list(range(len(base))) for v in o.values())


def test_summary_reads_peaks_spread_and_the_budget():
    def row(k, hwm, gain):
        return {"chars": 500, "k": k, "desc": 0, "ms": 10.0, "VmHWM": hwm, "VmRSS": hwm, "tokens": 100,
                "hwm_gain": gain}
    runs = {("g14-kd-s0", "deployed"): {
        "ascending": {"after_load": {"VmRSS": 200.0}, "peak_hwm": 350.0,
                      "rows": [row(2, 300.0, 5.0), row(64, 350.0, 50.0)]},
        "descending": {"after_load": {"VmRSS": 200.0}, "peak_hwm": 450.0, "rows": [row(64, 450.0, 150.0)]}}}
    s = rs.summarise(runs)["g14-kd-s0|deployed"]
    assert s["peak_hwm_mb"] == 450.0 and s["peak_spread_mb"] == 100.0 and s["orders_over_budget"] == 1
    assert s["max_hwm_gain_by_shape"]["500|64|0"] == 150.0
    assert set(s["latency_ms_by_bucket"]) == {"2", "21+"}


def test_drift_order_and_slope():
    o = rs.drift_order(2000, 32)
    assert len(o) == 2000 and set(o) == set(range(32)) and o == rs.drift_order(2000, 32)
    rows = [{"VmRSS": 300.0 + 0.001 * i + (5.0 if i % 7 == 0 else 0.0), "VmHWM": 320.0 + (1.0 if i > 1500 else 0.0)}
            for i in range(2000)]
    d = rs.drift(rows)
    assert abs(d["rss_slope_mb_per_1k"] - 1.0) < 0.05  # 0.001 MB per request
    assert d["hwm_growth_50_to_200_mb"] == 0.0 and d["hwm_growth_after_200_mb"] == 1.0
    assert rs.drift(rows[:300]) is None  # too short to read a slope
