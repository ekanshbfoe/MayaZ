"""kaggle/dualteacher/dt_lib.py: scheduler keeps both GPUs busy, requeues once; pool, cal split and batching."""
import importlib.util
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
if not (ROOT / "kaggle/dualteacher/dt_lib.py").exists():  # the slim Kaggle code package ships neither kernel nor script
    pytest.skip("Phase 1b code not shipped", allow_module_level=True)
spec = importlib.util.spec_from_file_location("dt_lib", ROOT / "kaggle/dualteacher/dt_lib.py")
L = importlib.util.module_from_spec(spec)
sys.modules["dt_lib"] = L  # dataclasses look the module up
spec.loader.exec_module(L)


def _jobs(durations, fail=(), pinned=None):
    busy, peak, lock, ran = [0], [0], threading.Lock(), []

    def mk(name, d):
        def run(gpu, attempt):
            with lock:
                busy[0] += 1
                peak[0] = max(peak[0], busy[0])
            time.sleep(d)
            with lock:
                busy[0] -= 1
                ran.append((name, gpu, attempt))
            return 1 if name in fail and (attempt == 0 or name.endswith("!")) else 0
        return L.Job(name, run, gpu=(pinned or {}).get(name))
    return [mk(n, d) for n, d in durations.items()], peak, ran


def test_both_gpus_stay_busy_and_qwen_runs_on_its_pinned_gpu():
    jobs, peak, ran = _jobs({"qwen": 0.08, "f0": 0.04, "f1": 0.04, "f2": 0.04, "f3": 0.04, "f4": 0.04},
                            pinned={"qwen": 1})
    t0 = time.time()
    done = L.Scheduler(jobs, [0, 1], poll_s=0.01).run()
    assert set(done.values()) == {"ok"} and peak[0] == 2
    assert next(g for n, g, _ in ran if n == "qwen") == 1
    assert time.time() - t0 < 0.08 + 0.04 * 5  # parallel, not serial (0.28 s)


def test_a_failed_job_is_requeued_once_then_recorded_and_others_continue():
    jobs, _, ran = _jobs({"f0": 0.01, "f1!": 0.01, "f2": 0.01}, fail={"f0", "f1!"})
    done = L.Scheduler(jobs, [0, 1], poll_s=0.01).run()
    assert done == {"f0": "ok", "f1!": "failed", "f2": "ok"}
    assert sorted(a for n, _, a in ran if n == "f0") == [0, 1] and len([1 for n, _, _ in ran if n == "f1!"]) == 2


def test_a_job_waits_until_it_is_ready():
    flag = threading.Event()
    jobs, _, ran = _jobs({"qwen": 0.01, "f0": 0.01})
    jobs[0].ready = flag.is_set
    threading.Timer(0.05, flag.set).start()
    done = L.Scheduler(jobs, [0], poll_s=0.01).run()
    assert done == {"qwen": "ok", "f0": "ok"} and [n for n, _, _ in ran] == ["f0", "qwen"]


def test_select_pool_drops_contaminated_rows_and_tops_up():
    def keys_of(s):
        return {s}
    rows = {"a": [{"rid": i, "state": f"a{i}"} for i in range(5)],
            "b": [{"rid": i, "state": f"b{i}"} for i in range(9)]}
    pool, st = L.select_pool(rows, {"a0", "a1", "a2"}, {"a": 4, "b": 4}, "s", keys_of)
    assert st["a"]["taken"] == 2 and st["b"]["taken"] == 6 and st["total"] == 8 and st["shortfall"] == 0
    assert not {"a0", "a1", "a2"} & {r["state"] for r in pool}
    assert pool == L.select_pool(rows, {"a0", "a1", "a2"}, {"a": 4, "b": 4}, "s", keys_of)[0]


def test_cal_split_is_about_ten_percent_and_deterministic():
    ids = [f"r{i}" for i in range(20000)]
    c = L.cal_split(ids, 0.1, "s", 3)
    assert 0.09 < len(c) / len(ids) < 0.11 and c == L.cal_split(ids, 0.1, "s", 3) and c != L.cal_split(ids, 0.1, "s", 4)


def test_grouped_batches_cover_every_row_once_with_less_padding():
    rng = np.random.default_rng(0)
    lengths = rng.integers(10, 256, 5000)
    bs = L.grouped_batches(lengths, 16, np.random.default_rng(1))
    flat = np.concatenate(bs)
    assert sorted(flat.tolist()) == list(range(5000))
    pad = sum(L.pad_len(lengths[b].max()) * len(b) for b in bs)
    rand = np.random.default_rng(1).permutation(5000)
    pad_rand = sum(L.pad_len(lengths[rand[i:i + 16]].max()) * len(rand[i:i + 16]) for i in range(0, 5000, 16))
    assert pad < 0.7 * pad_rand and L.pad_len(17) == 24
