"""32M Phase 0.6: limit detection on fake cgroup trees, memory-model inversion and the admission ladder."""
from pathlib import Path

import pytest
from app.memcap import (
    FRAC,
    MemEnvelope,
    MemModel,
    admit,
    detect_limit,
    load_curve,
    plan,
    render_lengths,
    tightened,
    token_cap,
    vm_status,
)

MB = 1 << 20


def tree(tmp_path: Path, files: dict[str, str]) -> str:
    for rel, text in files.items():
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text)
    return str(tmp_path)


MEMINFO = "MemTotal:       16000000 kB\nMemFree: 1 kB\n"


def test_cgroup_v2_limit_wins_over_host(tmp_path):
    root = tree(tmp_path, {"proc/self/cgroup": "0::/render/svc\n", "sys/fs/cgroup/render/svc/memory.max": str(512 * MB),
                           "proc/meminfo": MEMINFO})
    assert detect_limit(root, {}) == ("cgroup_v2", 512 * MB)


def test_cgroup_v2_unlimited_falls_back(tmp_path):
    root = tree(tmp_path, {"proc/self/cgroup": "0::/\n", "sys/fs/cgroup/memory.max": "max", "proc/meminfo": MEMINFO})
    assert detect_limit(root, {}) == ("meminfo_total", 16000000 * 1024)


def test_cgroup_v1_and_env_override(tmp_path):
    root = tree(tmp_path, {"sys/fs/cgroup/memory/memory.limit_in_bytes": str(1024 * MB), "proc/meminfo": MEMINFO})
    assert detect_limit(root, {}) == ("cgroup_v1", 1024 * MB)
    assert detect_limit(root, {"MAYAZ_MEM_LIMIT_MB": "512"}) == ("env", 512 * MB)
    root2 = tree(tmp_path / "u", {"sys/fs/cgroup/memory/memory.limit_in_bytes": "9223372036854771712"})
    assert detect_limit(root2, {})[0] == "unknown"


def test_render_default_when_no_container_limit(tmp_path):
    root = tree(tmp_path, {"proc/meminfo": MEMINFO})
    assert detect_limit(root, {"RENDER_SERVICE_ID": "x"}) == ("render_free_default", 512 * MB)


def test_memmodel_inversion_quadratic_linear_and_no_room():
    m = MemModel(base=280 * MB, a=20_000, b=80)
    l_max = m.max_length(400 * MB)
    assert m.peak(l_max) <= 400 * MB < m.peak(l_max + 1)
    lin = MemModel(base=200 * MB, a=40_000, b=0)
    assert lin.max_length(300 * MB) == int(100 * MB / 40_000)
    assert m.max_length(100 * MB) == 0


@pytest.mark.parametrize("limit_mb,expect_basis", [(512, "memory"), (4096, "quality")])
def test_token_cap_basis_and_rounding(limit_mb, expect_basis):
    m = MemModel(base=280 * MB, a=20_000, b=80)
    cap, basis = token_cap(limit_mb * MB, 30 * MB, m, l_quality=1536, l_hard=7999)
    assert basis == expect_basis and cap % 64 == 0
    if basis == "memory":
        assert m.peak(cap) <= 0.8 * limit_mb * MB - 30 * MB
    else:
        assert cap == 1536


def test_admission_ladder():
    assert admit(900, 300, 128, 1024) == "serve"
    assert admit(1500, 300, 128, 1024) == "truncate_state_head"
    assert admit(3000, 2000, 128, 1024) == "tournament"
    assert admit(3000, 2000, 128, 100) == "reject_413"


def test_vm_status(tmp_path):
    root = tree(tmp_path, {"proc/self/status": "Name: x\nVmHWM:\t  204800 kB\nVmRSS:\t  102400 kB\n"})
    assert vm_status(root) == {"VmHWM": 200.0, "VmRSS": 100.0}


def test_envelope_from_measured_steps():
    pts = ((549, 279.5 * MB), (1065, 290.1 * MB), (1213, 319.0 * MB), (1435, 312.9 * MB), (1536, 319.5 * MB))
    e = MemEnvelope(pts, margin=0.10)
    assert e.peak(100) == pytest.approx(279.5 * MB * 1.1)
    assert e.peak(1300) == pytest.approx(319.0 * MB * 1.1)  # running max: the 1,435 dip is not trusted
    assert e.peak(2000) > e.peak(1536)  # extrapolates upward past the last point
    assert e.max_length(1.1 * 300 * MB) == 1065
    assert e.max_length(1.1 * 279 * MB) == 0
    big = e.max_length(1.1 * 400 * MB)
    assert big > 1536 and e.peak(big) <= 1.1 * 400 * MB < e.peak(big + 1)
    cap, basis = token_cap(512 * MB, 30 * MB, e, l_quality=1536, l_hard=7999)
    assert (cap, basis) == (1536, "quality")


def test_render_lengths_stay_in_the_length_probes_family():
    # max_tokens 1,536 up to 1,536 positions, then positions + 1,024 (scripts/length_probe.render_for)
    assert render_lengths(1200, 4096) == (1152, 1152)  # below the shipped total: memory shrinks both
    assert render_lengths(2000, 4096) == (1536, 1536)
    assert render_lengths(3000, 4096) == (1920, 2944)
    assert render_lengths(9000, 4096) == (4096, 5120)  # the quality bound (length probe, 2026-10-31)
    assert render_lengths(9000, 512) == (512, 1536)  # V1: never probed past 512 positions


def test_plan_basis_hard_bound_and_the_400_mb_rule():
    pts = tuple((n, (260 + n / 20) * MB) for n in (128, 512, 1536, 3072, 5120))
    env = MemEnvelope(pts, margin=0.10)
    p = plan(512 * MB, "render_free_default", 20 * MB, env, l_quality=4096, l_hard=5120)
    assert FRAC * 512 == 400 and p["budget_mb"] == pytest.approx(380)
    assert p["basis"] == "memory" and env.peak(p["max_tokens"]) <= 380 * MB
    big = plan(64 << 30, "meminfo_total", 20 * MB, env, l_quality=4096, l_hard=5120)
    assert (big["max_positions"], big["max_tokens"], big["basis"]) == (4096, 5120, "quality")
    hard = plan(64 << 30, "meminfo_total", 20 * MB, env, l_quality=8000, l_hard=3000)
    assert hard["max_tokens"] <= 3000 and hard["basis"] == "hard"  # never past the longest measured length


def test_tightened_only_shrinks():
    pts = tuple((n, (260 + n / 20) * MB) for n in (128, 512, 1536, 3072, 5120))
    p = plan(64 << 30, "meminfo_total", 20 * MB, MemEnvelope(pts), l_quality=4096, l_hard=5120)
    t = tightened(p, 4096)
    assert t["max_tokens"] < p["max_tokens"] and t["tightened"] == 1
    assert tightened(t, 4096)["max_tokens"] < t["max_tokens"]


def test_curve_applies_only_to_the_graph_it_was_measured_on(tmp_path):
    import json
    model = tmp_path / "m.onnx"
    model.write_bytes(b"x" * 1000)
    curve = {"graph_size_bytes": 1000, "allocator": "p1", "points": [[128, 260 * MB], [1536, 300 * MB]],
             "rss_ref_mb": 230.0, "margin": 0.10}
    (tmp_path / "memcurve.json").write_text(json.dumps(curve))
    env, why = load_curve(tmp_path / "memcurve.json", model, "p1")
    assert env.peak(1536) == pytest.approx(330 * MB) and why == "ok" and env.l_hard == 1536
    assert load_curve(tmp_path / "memcurve.json", model, "off")[0] is None  # measured under another allocator
    model.write_bytes(b"x" * 999)
    assert load_curve(tmp_path / "memcurve.json", model, "p1") == (None, "graph size 999 != measured 1000")
    assert load_curve(tmp_path / "none.json", model, "p1") == (None, "no memcurve.json")
