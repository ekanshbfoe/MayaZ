"""Phase 1b kernel library (standard library + numpy only, so it is unit-tested locally on CPU).

- Scheduler: one worker thread per GPU pulls the next ready job from one shared queue, so neither card idles while
  work is left. A job may be pinned to a GPU (Qwen -> GPU 1); a failed job is requeued once (attempt 1 = the fp32
  fallback) and, if it fails again, is recorded as failed while the other jobs carry on (the run then exits non-zero).
- select_pool: the external teacher-training pool, decontaminated by segment keys, a fixed salted-hash order per
  source, fixed sizes (shortfall in one source is topped up from the next, total unchanged).
- cal_split: the fold's 10% temperature split, a salted-hash choice per row (same rows whichever GPU runs the fold).
- grouped_batches: shuffle, cut into mega-chunks of `mega` batches, sort each chunk by length, cut into batches,
  shuffle the batch order: every row once per epoch, little padding. pad_len rounds up to a multiple of 8.
"""
from __future__ import annotations

import hashlib
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np


def _h(*parts) -> str:
    return hashlib.blake2b("|".join(map(str, parts)).encode(), digest_size=8).hexdigest()


def select_pool(rows: dict[str, list[dict]], exclusion: set[str], sizes: dict[str, int], salt: str,
                keys_of: Callable[[str], set[str]]) -> tuple[list[dict], dict]:
    """rows: source -> rendered rows (each with 'rid' and 'state'); sizes: source -> wanted count, in top-up order."""
    stats, pool, carry = {}, [], 0
    for src, want in sizes.items():
        clean = [r for r in rows.get(src, []) if keys_of(r["state"]).isdisjoint(exclusion)]
        clean.sort(key=lambda r: _h(salt, src, r["rid"]))
        take = clean[:want + carry]
        carry = want + carry - len(take)
        pool += take
        stats[src] = {"raw": len(rows.get(src, [])), "clean": len(clean), "taken": len(take)}
    stats["total"] = len(pool)
    stats["shortfall"] = carry
    return pool, stats


def cal_split(ids: list[str], frac: float, salt: str, fold: int) -> set[str]:
    cut = int(frac * 2 ** 32)
    return {i for i in ids if int(_h(salt, "cal", fold, i)[:8], 16) < cut}


def pad_len(n: int, mult: int = 8) -> int:
    return -(-n // mult) * mult


def grouped_batches(lengths: np.ndarray, batch: int, rng: np.random.Generator, mega: int = 50) -> list[np.ndarray]:
    idx = rng.permutation(len(lengths))
    out = []
    for s in range(0, len(idx), batch * mega):
        chunk = idx[s:s + batch * mega]
        chunk = chunk[np.argsort(lengths[chunk], kind="stable")]
        out += [chunk[i:i + batch] for i in range(0, len(chunk), batch)]
    return [out[i] for i in rng.permutation(len(out))]


@dataclass
class Job:
    name: str
    run: Callable[[int, int], int]  # (gpu, attempt) -> exit code, 0 = success
    gpu: int | None = None  # pinned GPU, or None for any
    ready: Callable[[], bool] = lambda: True
    attempts: int = 0
    log: list[dict] = field(default_factory=list)


class Scheduler:
    def __init__(self, jobs: list[Job], gpus: list[int], max_attempts: int = 2, poll_s: float = 2.0,
                 stop: Callable[[], bool] = lambda: False):
        self.pending, self.gpus, self.max_attempts = list(jobs), gpus, max_attempts
        self.poll_s, self.stop = poll_s, stop
        self.done: dict[str, str] = {}
        self.cv = threading.Condition()
        self.running = 0

    def _next(self, gpu: int) -> Job | None:
        """The first ready job this GPU may run; None when nothing is left for it; raises Wait otherwise."""
        mine = [j for j in self.pending if j.gpu in (None, gpu)]
        if not mine or self.stop():
            return None
        for j in mine:
            if j.ready():
                self.pending.remove(j)
                return j
        raise _Wait

    def _worker(self, gpu: int) -> None:
        while True:
            with self.cv:
                while True:
                    try:
                        job = self._next(gpu)
                        break
                    except _Wait:
                        self.cv.wait(self.poll_s)
                if job is None:
                    return
                self.running += 1
            t0 = time.time()
            try:
                rc = job.run(gpu, job.attempts)
            except Exception as e:  # a crash in the launcher counts as a failed attempt
                rc = repr(e)
            with self.cv:
                self.running -= 1
                job.log.append({"gpu": gpu, "attempt": job.attempts, "rc": rc, "start": t0, "secs": time.time() - t0})
                job.attempts += 1
                if rc == 0:
                    self.done[job.name] = "ok"
                elif job.attempts < self.max_attempts:
                    self.pending.insert(0, job)
                else:
                    self.done[job.name] = "failed"
                self.cv.notify_all()

    def run(self) -> dict[str, str]:
        jobs = list(self.pending)
        threads = [threading.Thread(target=self._worker, args=(g,), daemon=True) for g in self.gpus]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        for j in jobs:
            self.done.setdefault(j.name, "not_run")
        return self.done


class _Wait(Exception):
    pass
