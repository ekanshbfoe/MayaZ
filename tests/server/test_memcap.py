"""32M Phase 0.6: limit detection on fake cgroup trees, memory-model inversion and the admission ladder."""
from pathlib import Path

import pytest
from app.memcap import MemEnvelope, MemModel, admit, detect_limit, token_cap, vm_status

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
