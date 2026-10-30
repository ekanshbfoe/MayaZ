"""TPU worker (kaggle/tpu_worker/worker.py): control parsing, scheduling, drain timing, lease, re-queue and an
end-to-end two-session run against an in-memory Kaggle with the stub shard child."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import shutil
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("tpu_worker", ROOT / "kaggle/tpu_worker/worker.py")
W = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(W)
STUB = ROOT / "kaggle/tpu_worker/stub_extract.py"
H = 3600


def job(cid, prio=0, typ="run_script", **kw):
    return {"id": cid, "type": typ, "project": "mayaz", "code_dataset": "o/code", "entrypoint": "x.py",
            "priority": prio, **kw}


def test_parse_control_defaults_and_rejections():
    s, c = W.parse_control({"commands": [job("a")]})
    assert s["poll_s"] == 60 and s["session_budget_h"] == 8.5 and c[0]["id"] == "a"
    for bad in ({"commands": [job("a"), job("a")]}, {"commands": [{"id": "x", "type": "rm_rf", "project": "p"}]},
                {"commands": [{"id": "x", "type": "run_script", "project": "p"}]},
                {"commands": [{"id": "x", "type": "cache_model", "model": "m"}]},
                {"settings": {"poll_seconds": 5}, "commands": []}):
        with pytest.raises(ValueError):
            W.parse_control(bad)


def test_apply_controls_and_next_job():
    s, cmds = W.parse_control({"commands": [job("lo", 1), job("hi", 9), job("hi2", 9), job("gone", 50),
                                            {"id": "c1", "type": "cancel", "target": "gone"},
                                            {"id": "s1", "type": "set", "values": {"poll_s": 5, "bogus": 1}}]})
    eff, cancelled, stop = W.apply_controls(s, cmds, {"done": {}})
    assert eff["poll_s"] == 5 and "bogus" not in eff and cancelled == {"gone"} and stop is None
    ledger = {"done": {}, "failures": {}}
    assert W.next_job(cmds, ledger, cancelled)["id"] == "hi"
    ledger["done"]["hi"] = {}
    assert W.next_job(cmds, ledger, cancelled)["id"] == "hi2"
    ledger["failures"]["hi2"] = 2
    assert W.next_job(cmds, ledger, cancelled)["id"] == "lo"
    _, _, stop = W.apply_controls(s, [*cmds, {"id": "st", "type": "stop"}], {"done": {}})
    assert stop["id"] == "st"
    _, _, stop = W.apply_controls(s, [*cmds, {"id": "st", "type": "stop"}], {"done": {"st": {}}})
    assert stop is None


def test_shards_and_resume():
    assert W.shards(5, 2) == [(0, 2), (2, 4), (4, 5)]
    assert W.pending_shards("j", 5, 2, {"shards": {"j": [0, 2]}}) == [(1, (2, 4))]


def test_drain_timing_and_shard_fit():
    s = dict(W.DEFAULTS)
    assert W.drain_at_s(s) == 8.0 * H
    assert not W.should_drain(8.0 * H - 1, s) and W.should_drain(8.0 * H, s)
    assert W.shard_fits(7.5 * H, 20 * 60, s) and not W.shard_fits(7.8 * H, 20 * 60, s)
    assert s["backstop_h"] < 9.0


def test_successor_alternates_and_lease():
    assert W.successor("a", ["a", "b"]) == "b" and W.successor("b", ["a", "b"]) == "a"
    assert W.lease_free(None, 1000, "me", 600)
    assert not W.lease_free({"session": "other", "state": "running", "heartbeat_unix": 900}, 1000, "me", 600)
    assert W.lease_free({"session": "other", "state": "running", "heartbeat_unix": 100}, 1000, "me", 600)
    assert W.lease_free({"session": "other", "state": "drained", "heartbeat_unix": 999}, 1000, "me", 600)


def test_should_requeue():
    s = dict(W.DEFAULTS)
    assert W.should_requeue(s, {}, None, False, 0) is None
    assert W.should_requeue(s, {}, {"id": "x"}, True, 0) == "stop command"
    assert W.should_requeue(s, {}, {"id": "x", "requeue": True}, True, 0) is None
    assert W.should_requeue({**s, "requeue": "if_work"}, {}, None, False, 0)
    assert W.should_requeue({**s, "requeue": "if_work"}, {}, None, True, 0) is None
    assert W.should_requeue({**s, "requeue_max_chain": 2}, {"chain": 1}, None, True, 0)
    assert W.should_requeue({**s, "max_tpu_h_per_week": 15}, {}, None, True, 8.0)


def test_quota_week_turns_over_on_saturday_utc():
    sat = 1_793_404_800  # 2026-10-31T00:00:00Z, the quota refresh reported by Kaggle
    assert W.quota_week(sat - 1) + 1 == W.quota_week(sat) == W.quota_week(sat + 6 * 86_400)


def test_protected_hits_and_child_env(tmp_path):
    p = tmp_path / "items.jsonl"
    p.write_text("".join(json.dumps({"id": i}) + "\n" for i in ("train/1", "gate1/paws/7")))
    prot = {hashlib.sha1(b"gate1/paws/7").hexdigest()}
    assert W.protected_hits(p, prot) == ["gate1/paws/7"]
    env = W.child_env("jumbo", {"PATH": "/bin", "PYTHONPATH": "/kaggle/input/mayaz-v2-code/src", "KAGGLE_KEY": "k",
                                "MAYAZ_DATA": "/x", "TPU_NAME": "t"})
    assert env == {"PATH": "/bin", "KAGGLE_KEY": "k", "TPU_NAME": "t", "MAYAZ_PROJECT": "jumbo"}


class FakeIO:
    """In-memory Kaggle: datasets are folders with a version counter; publishing a results dataset advances the
    fake clock by 10 minutes, so the drain is reached mid-job."""

    def __init__(self, root: Path, clock):
        self.root, self.clock, self.store, self.pushes = root, clock, {}, []

    def put(self, name, files):
        d = self.root / "store" / name / "v0"
        d.mkdir(parents=True)
        for k, v in files.items():
            (d / k).write_text(v) if isinstance(v, str) else shutil.copy(v, d / k)
        self.store[name] = (0, d)

    def version(self, name):
        return self.store[name][0] if name in self.store else None

    def download(self, name, dest):
        shutil.rmtree(dest, ignore_errors=True)
        shutil.copytree(self.store[name][1], dest)

    def publish(self, folder, name, note):
        v = (self.store[name][0] + 1) if name in self.store else 1
        d = self.root / "store" / name / f"v{v}"
        shutil.copytree(folder, d)
        self.store[name] = (v, d)
        if name.startswith("mayaz-tpu-results"):
            self.clock.t += 600

    def push(self, folder):
        self.pushes.append((json.loads((Path(folder) / "kernel-metadata.json").read_text()),
                            (Path(folder) / "worker.py").read_text()))


class Clock:
    t = 0.0

    def __call__(self):
        return self.t


def test_two_sessions_drain_resume_and_requeue(tmp_path, monkeypatch):
    clock = Clock()
    io = FakeIO(tmp_path, clock)
    items = "".join(json.dumps({"id": f"i{i}"}) + "\n" for i in range(10))
    io.put("code", {"stub_extract.py": STUB})
    io.put("work", {"items.jsonl": items})
    ctl = {"settings": {"session_budget_h": 1.0, "drain_margin_min": 30, "idle_policy": "timeout",
                        "idle_timeout_min": 0, "requeue": "if_work"},
           "commands": [{"id": "ex1", "type": "run_script", "project": "mayaz", "code_dataset": "o/code",
                         "entrypoint": "stub_extract.py", "items": "work/items.jsonl", "shard_items": 2}]}
    io.put("ctl", {"control.json": json.dumps(ctl), "worker.py": (ROOT / "kaggle/tpu_worker/worker.py").read_text()})
    monkeypatch.setattr(W.time, "sleep", lambda s: setattr(clock, "t", clock.t + s))
    jobd = {"owner": "o", "slug": "w-a", "slugs": ["w-a", "w-b"], "control": "ctl", "status": "st",
            "machine_shape": "Tpu1VmV38"}

    w1 = W.Worker(io, jobd, root=str(tmp_path / "s1"), clock=clock, wall=lambda: 1_793_404_800 + clock.t,
                  watchdog=False)
    w1.run()
    assert sorted(w1.ledger["shards"]["ex1"]) == [0, 1, 2] and "ex1" not in w1.ledger["done"]
    meta, code = io.pushes[-1]
    assert meta["id"] == "o/w-b" and meta["machine_shape"] == "Tpu1VmV38" and "'slug': 'w-b'" in code
    res = io.store["mayaz-tpu-results-mayaz"][1]
    assert sorted(p.name for p in (res / "ex1").glob("shard_*.done.json")) == [f"shard_0000{i}.done.json"
                                                                              for i in range(3)]
    status = json.loads((io.store["st"][1] / "status.json").read_text())
    assert status["state"] == "drained"

    clock.t = 0.0
    w2 = W.Worker(io, {**jobd, "slug": "w-b"}, root=str(tmp_path / "s2"), clock=clock,
                  wall=lambda: 1_793_404_800 + 7200 + clock.t, watchdog=False)
    w2.run()
    assert sorted(w2.ledger["shards"]["ex1"]) == [0, 1, 2, 3, 4] and "ex1" in w2.ledger["done"]
    assert len(io.pushes) == 1  # requeue=if_work: nothing left, no successor
    rows = [json.loads(x) for f in sorted((tmp_path / "s2/working/results/mayaz/ex1").glob("shard_*[0-9].jsonl"))
            for x in open(f)]
    assert [r["id"] for r in rows] == ["i6", "i7", "i8", "i9"]
    assert w2.ledger["chain"] == 1 and len(w2.ledger["sessions"]) == 2


def test_teacher_extract_refuses_protected_ids(tmp_path, monkeypatch):
    clock = Clock()
    io = FakeIO(tmp_path, clock)
    io.put("code", {"stub_extract.py": STUB})
    io.put("work", {"items.jsonl": json.dumps({"id": "calib_dev/3"}) + "\n"})
    ctl = {"settings": {"idle_policy": "timeout", "idle_timeout_min": 0, "requeue": "never"},
           "commands": [{"id": "t1", "type": "teacher_extract", "project": "mayaz", "code_dataset": "o/code",
                         "entrypoint": "stub_extract.py", "items": "work/items.jsonl"}]}
    io.put("ctl", {"control.json": json.dumps(ctl), "protected_ids.sha1.txt": hashlib.sha1(b"calib_dev/3").hexdigest()})
    monkeypatch.setattr(W.time, "sleep", lambda s: setattr(clock, "t", clock.t + s))
    w = W.Worker(io, {"owner": "o", "slug": "a", "slugs": ["a", "b"], "control": "ctl", "status": "st"},
                 root=str(tmp_path / "s"), clock=clock, wall=lambda: 1e9 + clock.t, watchdog=False)
    w.run()
    assert w.ledger["failures"]["t1"] == 2 and "t1" not in w.ledger["done"] and not io.pushes


def test_idle_limit_is_capped_at_90_minutes():
    assert W.idle_limit_s(dict(W.DEFAULTS)) == 90 * 60
    assert W.idle_limit_s({**W.DEFAULTS, "idle_timeout_min": 30}) == 30 * 60
    assert W.idle_limit_s({**W.DEFAULTS, "idle_timeout_min": 500}) == 90 * 60


def test_persistent_idle_worker_exits_and_requeues_at_90_minutes(tmp_path, monkeypatch):
    clock = Clock()
    io = FakeIO(tmp_path, clock)
    io.put("ctl", {"control.json": json.dumps({"commands": []}),
                   "worker.py": (ROOT / "kaggle/tpu_worker/worker.py").read_text()})
    monkeypatch.setattr(W.time, "sleep", lambda s: setattr(clock, "t", clock.t + s))
    w = W.Worker(io, {"owner": "o", "slug": "a", "slugs": ["a", "b"], "control": "ctl", "status": "st",
                      "machine_shape": "TpuV5E8"}, root=str(tmp_path / "s"), clock=clock, wall=lambda: 1e9 + clock.t,
                 watchdog=False)
    w.run()
    last = w.ledger["sessions"][-1]
    assert last["reason"] == "idle timeout" and last["next"] == "b"
    assert 90 * 60 <= clock.t < 90 * 60 + 2 * W.DEFAULTS["poll_s"]
    assert io.pushes[-1][0]["id"] == "o/b"


def test_lease_wait_is_bounded_and_leaves_the_holder_alone(tmp_path, monkeypatch):
    clock = Clock()
    io = FakeIO(tmp_path, clock)
    io.put("ctl", {"control.json": json.dumps({"commands": []})})
    io.put("st", {"status.json": json.dumps({"session": "a@1", "state": "running", "heartbeat_unix": 1e9}),
                  "ledger.json": json.dumps({"done": {}})})
    monkeypatch.setattr(W.time, "sleep", lambda s: setattr(clock, "t", clock.t + s))
    w = W.Worker(io, {"owner": "o", "slug": "b", "slugs": ["a", "b"], "control": "ctl", "status": "st"},
                 root=str(tmp_path / "s"), clock=clock, wall=lambda: 1e9, watchdog=False)
    w.run()
    assert clock.t > 90 * 60 and not io.pushes and io.store["st"][0] == 0
