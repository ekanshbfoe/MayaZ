"""Persistent, remotely commanded Kaggle TPU worker (doc/V2_32M_ROADMAP.md §1.4).

The worker never exits for lack of work. It polls the private control dataset (version-gated), runs commands by
priority (exactly once per command id, resumable per shard), publishes a heartbeat and a ledger to the status dataset,
uploads every finished shard to the project's results dataset, drains itself before Kaggle's 9-hour TPU limit and
queues its successor (the other of two notebook slugs). The control dataset also carries the worker source, so a new
worker version reaches the next session without re-staging.

Command types: cache_model, run_script (optionally sharded over an item file), teacher_extract (a sharded run_script
with the protected-id guard), bench (alias of run_script), set, cancel, stop.
Sharded jobs use a long-lived child process speaking JSON lines: the worker writes {"shard", "start", "end", "out"},
the child answers {"shard", "ok", "n", ...} once the shard file is complete, so a model is loaded once per session.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import threading
import time
import traceback
from pathlib import Path

JOB = {}  # replaced by scripts/tpu_router.py
DEFAULTS = {"poll_s": 60, "status_every_s": 600, "session_budget_h": 8.5, "drain_margin_min": 30,
            "backstop_h": 8.75, "idle_policy": "persist", "idle_timeout_min": None, "requeue": "always",
            "requeue_max_chain": None, "max_tpu_h_per_week": None, "lease_s": 600, "shard_timeout_min": 60}
HARD_IDLE_MIN = 90  # engineer 2026-10-30: Kaggle cuts a TPU session after ~2 h of unused chips; never idle past this
JOB_TYPES = {"cache_model", "run_script", "teacher_extract", "bench"}
CTL_TYPES = {"set", "cancel", "stop"}
REQUIRED = {"cache_model": ("model",), "run_script": ("code_dataset", "entrypoint"),
            "teacher_extract": ("code_dataset", "entrypoint", "items"), "bench": ("code_dataset", "entrypoint")}


# ----------------------------------------------------------------------------------------------- pure logic (tested)
def parse_control(d: dict) -> tuple[dict, list[dict]]:
    """Validate control.json; returns (settings with defaults, commands). Raises ValueError on any malformed entry."""
    if not isinstance(d, dict) or not isinstance(d.get("commands", []), list):
        raise ValueError("control.json must be an object with a 'commands' list")
    unknown = set(d.get("settings", {})) - set(DEFAULTS)
    if unknown:
        raise ValueError(f"unknown settings {sorted(unknown)}")
    settings = {**DEFAULTS, **d.get("settings", {})}
    seen, cmds = set(), []
    for c in d.get("commands", []):
        cid, typ = c.get("id"), c.get("type")
        if not cid or cid in seen:
            raise ValueError(f"missing or duplicate command id {cid!r}")
        seen.add(cid)
        if typ not in JOB_TYPES | CTL_TYPES:
            raise ValueError(f"{cid}: unknown type {typ!r}")
        missing = [k for k in REQUIRED.get(typ, ()) if not c.get(k)]
        if missing:
            raise ValueError(f"{cid}: missing {missing}")
        if typ in JOB_TYPES and not c.get("project"):
            raise ValueError(f"{cid}: a job needs a project")
        cmds.append({"priority": 0, **c})
    return settings, cmds


def apply_controls(settings: dict, cmds: list[dict], ledger: dict) -> tuple[dict, set[str], dict | None]:
    """Fold set / cancel / stop commands: returns (effective settings, cancelled ids, the stop command or None)."""
    eff, cancelled, stop = dict(settings), set(ledger.get("cancelled", [])), None
    for c in cmds:
        if c["type"] == "set":
            eff.update({k: v for k, v in c.get("values", {}).items() if k in DEFAULTS})
        elif c["type"] == "cancel":
            cancelled.add(c["target"])
        elif c["type"] == "stop" and c["id"] not in ledger.get("done", {}):
            stop = c
    return eff, cancelled, stop


def next_job(cmds: list[dict], ledger: dict, cancelled: set[str]) -> dict | None:
    """Highest priority first, then id; skips done, cancelled and failed-twice jobs."""
    fails = ledger.get("failures", {})
    todo = [c for c in cmds if c["type"] in JOB_TYPES and c["id"] not in ledger.get("done", {})
            and c["id"] not in cancelled and fails.get(c["id"], 0) < 2]
    return min(todo, key=lambda c: (-c["priority"], c["id"])) if todo else None


def shards(n_items: int, shard_items: int) -> list[tuple[int, int]]:
    shard_items = max(1, int(shard_items))
    return [(a, min(a + shard_items, n_items)) for a in range(0, n_items, shard_items)]


def pending_shards(cid: str, n_items: int, shard_items: int, ledger: dict) -> list[tuple[int, tuple[int, int]]]:
    done = set(ledger.get("shards", {}).get(cid, []))
    return [(i, r) for i, r in enumerate(shards(n_items, shard_items)) if i not in done]


def idle_limit_s(settings: dict) -> float:
    """Idle (no job running) seconds before the session saves, exits and re-queues. Settings may lower the hard
    90-minute cap, never raise it; idle_policy "persist" means persist up to the cap."""
    t = settings.get("idle_timeout_min")
    return min(HARD_IDLE_MIN if t is None else t, HARD_IDLE_MIN) * 60


def drain_at_s(settings: dict) -> float:
    return settings["session_budget_h"] * 3600 - settings["drain_margin_min"] * 60


def should_drain(uptime_s: float, settings: dict) -> bool:
    return uptime_s >= drain_at_s(settings)


def shard_fits(uptime_s: float, est_shard_s: float, settings: dict) -> bool:
    """Start a shard only if it ends before the drain point (estimate from measured shard times)."""
    return uptime_s + est_shard_s < drain_at_s(settings)


def successor(slug: str, slugs: list[str]) -> str:
    return slugs[(slugs.index(slug) + 1) % len(slugs)]


def lease_free(status: dict | None, now: float, me: str, lease_s: float) -> bool:
    """Another session holds the lease while its heartbeat is younger than lease_s and it has not drained."""
    if not status or status.get("session") == me or status.get("state") in ("drained", "stopped", "failed",
                                                                                     "aborted_no_tpu"):
        return True
    return now - float(status.get("heartbeat_unix", 0)) > lease_s


def should_requeue(settings: dict, ledger: dict, stop: dict | None, work_left: bool, week_h_used: float) -> str | None:
    """None to re-queue, else the reason not to."""
    if stop is not None and not stop.get("requeue", False):
        return "stop command"
    if settings["requeue"] == "never" or (settings["requeue"] == "if_work" and not work_left):
        return f"requeue={settings['requeue']}"
    cap = settings["requeue_max_chain"]
    if cap is not None and ledger.get("chain", 0) + 1 >= cap:
        return "requeue_max_chain reached"
    if settings["max_tpu_h_per_week"] is not None and week_h_used + settings["session_budget_h"] > \
            settings["max_tpu_h_per_week"]:
        return "max_tpu_h_per_week reached"
    return None


def set_job(code: str, job: dict) -> str:
    """Substitute the first top-level `JOB = ...` line (works on a staged copy too)."""
    import re
    return re.sub(r"^JOB = .*$", lambda _: f"JOB = {job!r}  # replaced by scripts/tpu_router.py", code, count=1,
                  flags=re.M)


def quota_week(unix: float) -> int:
    """Kaggle's accelerator quota resets on Saturdays 00:00 UTC; the first Saturday after the epoch is 172,800 s."""
    return int((unix - 172_800) // 604_800)


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def protected_hits(items_path: str | Path, protected: set[str]) -> list[str]:
    """Item ids (sha1 of the id string) that appear in the protected-set index."""
    hits = []
    with open(items_path) as f:
        for line in f:
            iid = json.loads(line)["id"]
            if hashlib.sha1(iid.encode()).hexdigest() in protected:
                hits.append(iid)
    return hits


def child_env(project: str, base: dict) -> dict:
    """Side projects get no MayaZ paths; credentials pass through for their own uploads."""
    keep = ("PATH", "HOME", "LANG", "TPU_NAME", "XRT_TPU_CONFIG", "PJRT_DEVICE", "KAGGLE_USERNAME", "KAGGLE_KEY",
            "KAGGLE_API_TOKEN", "HF_HOME", "PYTHONUNBUFFERED")
    env = {k: v for k, v in base.items() if k in keep or k.startswith(("TPU_", "XLA_"))}
    env["MAYAZ_PROJECT"] = project
    return env


# ------------------------------------------------------------------------------------------------------- Kaggle I/O
class KaggleIO:
    """Thin wrapper over the Kaggle API; every call is retried with back-off by the caller."""

    def __init__(self, owner: str):
        _load_credentials()
        from kaggle.api.kaggle_api_extended import KaggleApi
        self.api, self.owner = KaggleApi(), owner
        self.api.authenticate()

    def version(self, name: str) -> int | None:
        for d in self.api.dataset_list(user=self.owner, search=name) or []:
            if d and d.ref == f"{self.owner}/{name}":
                v = getattr(d, "current_version_number", None) or getattr(d, "currentVersionNumber", None)
                return int(v or 0)
        return None

    def download(self, name: str, dest: str) -> None:
        shutil.rmtree(dest, ignore_errors=True)
        self.api.dataset_download_files(f"{self.owner}/{name}", path=dest, unzip=True, quiet=True, force=True)

    def publish(self, folder: str, name: str, note: str) -> None:
        meta = Path(folder) / "dataset-metadata.json"
        meta.write_text(json.dumps({"title": name, "id": f"{self.owner}/{name}", "licenses": [{"name": "other"}]}))
        if self.version(name) is None:
            self.api.dataset_create_new(folder, public=False, quiet=True, dir_mode="zip")
        else:
            self.api.dataset_create_version(folder, note, quiet=True, dir_mode="zip")

    def push(self, folder: str) -> int:
        """Returns the new version number; raises when Kaggle refuses (e.g. the slug already has a queued run)."""
        r = self.api.kernels_push(folder)
        if getattr(r, "error", None) or not getattr(r, "version_number", None):
            raise RuntimeError(f"kernels push refused: {getattr(r, 'error', None) or 'no version created'}")
        return int(r.version_number)


def _load_credentials() -> None:
    """The engineer's token is in the environment; on Kaggle it may also sit in Kaggle Secrets."""
    if os.environ.get("KAGGLE_API_TOKEN") or (os.environ.get("KAGGLE_USERNAME") and os.environ.get("KAGGLE_KEY")):
        return
    try:
        from kaggle_secrets import UserSecretsClient
        sc = UserSecretsClient()
        for name in ("KAGGLE_API_TOKEN", "KAGGLE_USERNAME", "KAGGLE_KEY"):
            try:
                os.environ[name] = sc.get_secret(name)
            except Exception:
                pass
    except ImportError:
        pass


def retry(fn, *a, tries: int = 6, first_s: float = 60, **kw):
    delay = first_s
    for i in range(tries):
        try:
            return fn(*a, **kw)
        except Exception:
            if i == tries - 1:
                raise
            log(f"api error, retry in {delay:.0f}s: {traceback.format_exc(limit=1).strip().splitlines()[-1]}")
            time.sleep(delay)
            delay = min(delay * 2, 600)


def log(msg: str) -> None:
    print(f"[tpu-worker] [{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ---------------------------------------------------------------------------------------------------------- worker
class Worker:
    def __init__(self, io, job: dict, root: str = "/kaggle", clock=time.monotonic, wall=time.time,
                 watchdog: bool = True):
        self.io, self.job, self.clock, self.wall, self.use_watchdog = io, job, clock, wall, watchdog
        self.t0 = clock()
        self.me = f"{job['slug']}@{int(wall())}"
        self.work = Path(root) / "working"
        self.tmp = Path(root) / "temp" / "tpu_worker"
        self.tmp.mkdir(parents=True, exist_ok=True)
        self.work.mkdir(parents=True, exist_ok=True)
        self.finalised = threading.Lock()
        self.ledger: dict = {"done": {}, "shards": {}, "failures": {}, "cancelled": [], "chain": 0}
        self.settings, self.cmds, self.ctl_version = dict(DEFAULTS), [], None
        self.state, self.current, self.children = "starting", None, []
        self.io_lock = threading.Lock()
        self.last_status = -1e9
        self.shard_s: dict[str, float] = {}
        self.draining = threading.Event()

    def uptime(self) -> float:
        return self.clock() - self.t0

    # -- remote state
    def load_status(self) -> dict | None:
        d = self.tmp / "status_in"
        if retry(self.io.version, self.job["status"]) is None:
            return None
        retry(self.io.download, self.job["status"], str(d))
        if (d / "ledger.json").exists():
            self.ledger = {**self.ledger, **json.loads((d / "ledger.json").read_text())}
        return json.loads((d / "status.json").read_text()) if (d / "status.json").exists() else None

    def poll_control(self) -> None:
        v = retry(self.io.version, self.job["control"])
        if v is None or v == self.ctl_version:
            return
        d = self.tmp / "control"
        retry(self.io.download, self.job["control"], str(d))
        try:
            self.settings, self.cmds = parse_control(json.loads((d / "control.json").read_text()))
            self.ctl_version = v
            log(f"control v{v}: {len(self.cmds)} commands")
        except (ValueError, json.JSONDecodeError) as e:
            log(f"control v{v} rejected, keeping v{self.ctl_version}: {e}")
            self.ctl_version = v

    def publish_status(self, force: bool = False) -> None:
        if not force and self.clock() - self.last_status < self.settings["status_every_s"]:
            return
        self.last_status = self.clock()
        d = self.tmp / "status_out"
        d.mkdir(parents=True, exist_ok=True)
        st = {"session": self.me, "slug": self.job["slug"], "state": self.state, "heartbeat_unix": self.wall(),
              "uptime_h": round(self.uptime() / 3600, 3), "drain_at_h": round(drain_at_s(self.settings) / 3600, 3),
              "control_version": self.ctl_version, "current": self.current, "shard_s": self.shard_s}
        (d / "status.json").write_text(json.dumps(st, indent=1))
        (d / "ledger.json").write_text(json.dumps(self.ledger, indent=1))
        shutil.copy(d / "status.json", self.work / "status.json")
        with self.io_lock:
            retry(self.io.publish, str(d), self.job["status"], f"{self.state} {st['uptime_h']}h")

    def upload_results(self, project: str) -> None:
        d = self.work / "results" / project
        if d.exists():
            with self.io_lock:
                retry(self.io.publish, str(d), f"mayaz-tpu-results-{project}", f"{self.me} {self.current}")

    # -- jobs
    def fetch_code(self, c: dict) -> Path:
        name = c["code_dataset"].split("/")[-1]
        d = self.tmp / "code" / name
        if not d.exists():
            retry(self.io.download, name, str(d))
        ep = d / c["entrypoint"]
        if c.get("code_sha256") and sha256_file(ep) != c["code_sha256"]:
            raise RuntimeError(f"{c['id']}: entrypoint sha256 mismatch")
        return ep

    def run_job(self, c: dict) -> bool:
        """True when the job finished; False when it was interrupted by the drain (resumed next session)."""
        out = self.work / "results" / c["project"] / c["id"]
        out.mkdir(parents=True, exist_ok=True)
        if c["type"] == "cache_model":
            from huggingface_hub import snapshot_download
            snapshot_download(c["model"], revision=c.get("revision"), local_dir=str(self.tmp / "models" / c["id"]))
            (out / "cached.json").write_text(json.dumps({"model": c["model"], "revision": c.get("revision")}))
            return True
        ep = self.fetch_code(c)
        items = c.get("items")
        if not items:
            return self.run_plain(c, ep, out)
        name = items.split("/")[0]
        idir = self.tmp / "items" / name
        if not idir.exists():
            retry(self.io.download, name, str(idir))
        ipath = idir / items.split("/", 1)[1]
        if c.get("items_sha256") and sha256_file(ipath) != c["items_sha256"]:
            raise RuntimeError(f"{c['id']}: items sha256 mismatch")
        if c["type"] == "teacher_extract":
            hits = protected_hits(ipath, self.protected())
            if hits:
                raise RuntimeError(f"{c['id']}: {len(hits)} protected item ids, e.g. {hits[:3]}")
        n = sum(1 for _ in open(ipath))
        return self.run_sharded(c, ep, ipath, n, out)

    def protected(self) -> set[str]:
        p = self.tmp / "control" / "protected_ids.sha1.txt"
        if not p.exists():
            raise RuntimeError("protected-id index missing from the control dataset")
        return set(p.read_text().split())

    def run_plain(self, c: dict, ep: Path, out: Path) -> bool:
        left_s = drain_at_s(self.settings) - self.uptime()
        limit = min(c.get("max_minutes", 60) * 60, left_s)
        p = subprocess.Popen([sys.executable, str(ep), "--out", str(out), *c.get("args", [])], cwd=str(ep.parent),
                             env=child_env(c["project"], os.environ))
        self.children.append(p)
        try:
            rc = p.wait(timeout=max(1.0, limit))
        except subprocess.TimeoutExpired:
            p.kill()
            p.wait()
            return False
        finally:
            self.children.remove(p)
        if rc:
            raise RuntimeError(f"{c['id']}: exit {rc}")
        self.upload_results(c["project"])
        return True

    def run_sharded(self, c: dict, ep: Path, ipath: Path, n: int, out: Path) -> bool:
        todo = pending_shards(c["id"], n, c.get("shard_items", 2000), self.ledger)
        if not todo:
            return True
        p = subprocess.Popen([sys.executable, str(ep), "--items", str(ipath), *c.get("args", [])],
                             cwd=str(ep.parent), env=child_env(c["project"], os.environ), stdin=subprocess.PIPE,
                             stdout=subprocess.PIPE, text=True, bufsize=1)
        self.children.append(p)
        try:
            for i, (a, b) in todo:
                est = self.shard_s.get(c["id"], 0.0)
                if self.draining.is_set() or not shard_fits(self.uptime(), est, self.settings):
                    return False
                self.poll_control()
                eff, cancelled, stop = apply_controls(self.settings, self.cmds, self.ledger)
                if c["id"] in cancelled or (stop and stop.get("after") in ("shard", "now")):
                    return False
                t = self.clock()
                p.stdin.write(json.dumps({"shard": i, "start": a, "end": b, "out": str(out / f"shard_{i:05d}.jsonl")})
                              + "\n")
                p.stdin.flush()
                reply = p.stdout.readline()
                if not reply:
                    raise RuntimeError(f"{c['id']}: child exited during shard {i}")
                r = json.loads(reply)
                if not r.get("ok"):
                    raise RuntimeError(f"{c['id']}: shard {i} failed: {r}")
                (out / f"shard_{i:05d}.done.json").write_text(json.dumps(r))
                self.shard_s[c["id"]] = self.clock() - t
                self.upload_results(c["project"])
                self.ledger["shards"].setdefault(c["id"], []).append(i)
                self.publish_status()
            return True
        finally:
            if p.poll() is None:
                p.stdin.close()
                try:
                    p.wait(timeout=60)
                except subprocess.TimeoutExpired:
                    p.kill()
            self.children.remove(p)

    # -- lifecycle
    def watchdog(self) -> None:
        while True:
            time.sleep(15)
            if self.uptime() >= self.settings["backstop_h"] * 3600:
                log("backstop: forcing the drain")
                self.draining.set()
                for p in list(self.children):
                    p.kill()
                time.sleep(300)
                log("backstop: main loop did not finish, finalising from the watchdog")
                self.finalise("backstop")
                os._exit(0)

    def run(self) -> None:
        self.state = "leasing"
        self.poll_control()
        while True:
            status = self.load_status()
            if lease_free(status, self.wall(), self.me, self.settings["lease_s"]):
                break
            if self.uptime() > idle_limit_s(self.settings):
                # the holder is alive and re-queues on its own drain; exit without touching the shared status
                log(f"lease held by {status.get('session')} past the idle limit; exiting without re-queue")
                return None
            log(f"lease held by {status.get('session')}; waiting")
            time.sleep(self.settings["poll_s"])
        self.ledger["chain"] = self.ledger.get("chain", 0) + (1 if status else 0)
        if self.use_watchdog:
            threading.Thread(target=self.watchdog, daemon=True).start()
        self.state, idle_since = "running", self.t0  # bring-up and lease wait count as idle
        self.publish_status(force=True)
        while not should_drain(self.uptime(), self.settings) and not self.draining.is_set():
            self.poll_control()
            eff, cancelled, stop = apply_controls(self.settings, self.cmds, self.ledger)
            self.settings = eff
            if stop is not None and stop.get("after", "current_job") in ("now", "current_job", "shard"):
                self.ledger["done"][stop["id"]] = {"at": self.wall()}
                return self.finalise("stop", stop)
            c = next_job(self.cmds, self.ledger, cancelled)
            if c is None:
                self.state = "idle"
                idle_since = self.clock() if idle_since is None else idle_since
                if self.clock() - idle_since >= idle_limit_s(self.settings):
                    return self.finalise("idle timeout")
                self.publish_status()
                time.sleep(self.settings["poll_s"])
                continue
            idle_since, self.state, self.current = None, "running", c["id"]
            log(f"job {c['id']} ({c['type']}, {c['project']})")
            try:
                if self.run_job(c):
                    self.ledger["done"][c["id"]] = {"at": self.wall(), "session": self.me}
                else:
                    _, cancelled, stop = apply_controls(self.settings, self.cmds, self.ledger)
                    if c["id"] not in cancelled and stop is None:
                        self.draining.set()  # no time left for another shard of this job in this session
            except Exception as e:
                self.ledger["failures"][c["id"]] = self.ledger["failures"].get(c["id"], 0) + 1
                log(f"job {c['id']} failed: {e}")
            self.current = None
            self.publish_status(force=True)
        return self.finalise("drain")

    def finalise(self, reason: str, stop: dict | None = None) -> None:
        if not self.finalised.acquire(blocking=False):
            return  # the watchdog and the main loop never both finalise
        self.state = "draining"
        for proj in {c.get("project") for c in self.cmds if c.get("project")}:
            try:
                self.upload_results(proj)
            except Exception as e:
                log(f"results upload failed for {proj}: {e}")
        _, cancelled, _ = apply_controls(self.settings, self.cmds, self.ledger)
        work_left = next_job(self.cmds, self.ledger, cancelled) is not None
        week = str(quota_week(self.wall()))
        used = self.ledger.setdefault("tpu_h_by_week", {})
        used[week] = round(used.get(week, 0.0) + self.uptime() / 3600, 3)
        why_not = should_requeue(self.settings, self.ledger, stop, work_left, used[week])
        nxt = None
        if why_not is None:
            nxt = successor(self.job["slug"], self.job["slugs"])
            try:
                self.push_successor(nxt)
            except Exception as e:
                why_not, nxt = f"push failed: {e}", None
        self.ledger.setdefault("sessions", []).append({"session": self.me, "uptime_h": round(self.uptime() / 3600, 3),
                                                       "reason": reason, "next": nxt, "no_requeue": why_not})
        self.state = "stopped" if reason == "stop" else "drained"
        self.publish_status(force=True)
        log(f"exit: {reason}; successor {nxt or '-'} ({why_not or 'queued'})")

    def push_successor(self, slug: str) -> None:
        """Kaggle allows one batch TPU session (running + queued), so this session cannot queue the next TPU run
        itself: it pushes the CPU re-queuer (requeuer.py), which retries the TPU push until this session has ended."""
        ctl = self.tmp / "control"
        src = ctl / "worker.py" if (ctl / "worker.py").exists() else Path(self.job.get("self_path", __file__))
        job = {**self.job, "slug": slug}
        meta = {"id": f"{self.job['owner']}/{slug}", "title": slug, "code_file": "worker.py", "language": "python",
                "kernel_type": "script", "is_private": True, "enable_gpu": False, "enable_internet": True,
                "dataset_sources": [], "competition_sources": [], "kernel_sources": [], "model_sources": []}
        if self.job.get("machine_shape"):
            meta.update({"enable_tpu": True, "machine_shape": self.job["machine_shape"]})
        rq = self.job.get("requeuer_slug", "mayaz-tpu-requeuer")
        rjob = {"owner": self.job["owner"], "worker_code": set_job(src.read_text(), job), "metadata": meta}
        d = self.tmp / "push"
        shutil.rmtree(d, ignore_errors=True)
        d.mkdir(parents=True)
        (d / "requeuer.py").write_text(set_job((ctl / "requeuer.py").read_text(), rjob))
        (d / "kernel-metadata.json").write_text(json.dumps(
            {"id": f"{self.job['owner']}/{rq}", "title": rq, "code_file": "requeuer.py", "language": "python",
             "kernel_type": "script", "is_private": True, "enable_gpu": False, "enable_tpu": False,
             "enable_internet": True, "dataset_sources": [], "competition_sources": [], "kernel_sources": [],
             "model_sources": []}, indent=1))
        retry(self.io.push, str(d), tries=3)

TPU_COUNT_CODE = ("import jax\ntry:\n    print(len(jax.devices('tpu')))\nexcept Exception:\n    print(0)")


def tpu_device_count(run=subprocess.run, accel_glob: str = "/dev/accel*") -> tuple[int, str]:
    """(chips, how). JAX first (jax.devices('tpu')); if JAX cannot answer, count the accelerator device files.
    Kaggle may silently start a TPU request on a plain CPU machine, which reads 0 here."""
    import glob as _glob
    try:
        r = run([sys.executable, "-c", TPU_COUNT_CODE], capture_output=True, text=True, timeout=180)
        n = int((r.stdout or "0").strip().splitlines()[-1])
        if n > 0:
            return n, "jax"
    except Exception:
        pass
    n = len(_glob.glob(accel_glob))
    return n, "dev_accel" if n else "none"


def tpu_preflight(job: dict, count=tpu_device_count) -> tuple[bool, dict]:
    """Abort decision taken before anything else runs. Only TPU profiles are checked (the CPU dry run is not)."""
    if not job.get("require_tpu"):
        return True, {"checked": False}
    n, how = count()
    info = {"checked": True, "tpu_chips": n, "how": how, "expected": job.get("expected_chips", 8)}
    if n and n < info["expected"]:
        log(f"warning: {n} TPU chips, expected {info['expected']}")
    return n > 0, info


def bringup(work: Path) -> dict:
    """Pinned Kaggle client, then a best-effort accelerator self-test recorded in env.json (never blocks the worker)."""
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", f"kaggle=={JOB.get('kaggle_version', '2.2.4')}"],
                   check=False)
    env = {"python": sys.version.split()[0], "machine_shape": JOB.get("machine_shape")}
    probes = {"jax": "import jax; print(jax.__version__, jax.devices())",
              "torch_xla": "import torch_xla, torch_xla.core.xla_model as xm; print(torch_xla.__version__, "
                           "xm.xla_device())"}
    for name, code in probes.items():
        try:
            r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=300)
            env[name] = (r.stdout or r.stderr).strip()[-500:]
        except Exception as e:
            env[name] = f"probe failed: {e}"
    work.mkdir(parents=True, exist_ok=True)
    (work / "env.json").write_text(json.dumps(env, indent=1))
    log(f"bring-up: {json.dumps(env)[:800]}")
    return env


def main() -> None:
    if not JOB:
        sys.exit("JOB is empty: stage with scripts/tpu_router.py queue")
    log(f"start {JOB['slug']}")
    ok, info = tpu_preflight(JOB)
    work = Path("/kaggle/working")
    work.mkdir(parents=True, exist_ok=True)
    (work / "tpu_preflight.json").write_text(json.dumps(info))
    if not ok:
        # silent CPU fallback: abort at once, no idling, no re-queue (a glitch could otherwise loop the queue)
        log(f"ABORT: no TPU chips detected ({info}); exiting without work or re-queue")
        try:
            io = KaggleIO(JOB["owner"])
            d = Path("/kaggle/temp/tpu_worker/status_abort")
            d.mkdir(parents=True, exist_ok=True)
            (d / "status.json").write_text(json.dumps({"session": f"{JOB['slug']}@{int(time.time())}",
                                                       "slug": JOB["slug"], "state": "aborted_no_tpu",
                                                       "heartbeat_unix": time.time(), "preflight": info}))
            io.publish(str(d), JOB["status"], "aborted: no TPU")  # one try, best effort, so the abort is visible
        except Exception as e:
            log(f"abort status not published: {e}")
        sys.exit(3)
    log(f"TPU preflight: {info}")
    bringup(work)
    Worker(KaggleIO(JOB["owner"]), JOB).run()


if __name__ == "__main__":
    main()
