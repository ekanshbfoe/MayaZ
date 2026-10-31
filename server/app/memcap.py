"""Dynamic RAM-aware token cap (32M roadmap Phase 0.6). Pure functions; app/inference.py (Model.configure_cap) and
app/main.py wire them in at start-up (engineer decision 2026-10-31).

The memory budget comes from the tightest visible limit (cgroup v2, cgroup v1, MAYAZ_MEM_LIMIT_MB, Render's free-plan
default, host MemTotal). The cap inverts the artefact's measured memory model peak(L) = base + a*L + b*L^2 against
budget = frac * limit - server_overhead, then takes min(L_mem, L_quality, L_hard), rounded down to a multiple of
64. No latency cap (engineer decision D3). Each request is then served, truncated (state head kept), sent to the
tournament (the options alone do not fit) or refused with 413.
"""
from __future__ import annotations

import math
import os
from dataclasses import dataclass
from pathlib import Path

UNLIMITED = 1 << 60
RENDER_FREE_MB = 512
FRAC = 400 / 512  # budget share of the limit: 400 MB on Render's 512 MB box (the server's RSS rule), not 0.8
BASE_TOKENS = 1536  # the shipped max_tokens; the length probe's render family (scripts/length_probe.render_for):
OPTION_ROOM = 1024  # above 1,536 positions, max_tokens = positions + 1,024 (the options' room beside the state)
STEP = 64


@dataclass(frozen=True)
class MemModel:
    """peak RSS in bytes at sequence length L, for one artefact (fitted on Kaggle CPU, shipped in models.json)."""
    base: float
    a: float
    b: float

    def peak(self, length: int) -> float:
        return self.base + self.a * length + self.b * length * length

    def max_length(self, budget: float) -> int:
        """Largest L with peak(L) <= budget (0 if even the model alone does not fit)."""
        room = budget - self.base
        if room <= 0:
            return 0
        if self.b > 0:
            return int((-self.a + math.sqrt(self.a * self.a + 4 * self.b * room)) / (2 * self.b))
        return int(room / self.a) if self.a > 0 else 1 << 31


@dataclass(frozen=True)
class MemEnvelope:
    """Conservative step envelope over measured peaks [(L, bytes)] (the 2026-10-30 bench showed ONNX Runtime's arena
    growing in steps, so a quadratic fit misstates it by up to 42 MB). peak(L) is the running maximum of the measured
    peaks at lengths <= the first measured length >= L, times (1 + margin); past the last point it extrapolates with the
    steepest measured slope."""
    points: tuple[tuple[int, float], ...]
    margin: float = 0.10

    def _env(self) -> list[tuple[int, float]]:
        out, run = [], 0.0
        for length, b in sorted(self.points):
            run = max(run, b)
            out.append((length, run))
        return out

    def peak(self, length: int) -> float:
        env = self._env()
        for pl, b in env:
            if length <= pl:
                return b * (1 + self.margin)
        slope = max(max((b2 - b1) / (l2 - l1) for (l1, b1), (l2, b2) in zip(env, env[1:], strict=False)), 0.0) \
            if len(env) > 1 else 0.0
        return (env[-1][1] + slope * (length - env[-1][0])) * (1 + self.margin)

    @property
    def l_hard(self) -> int:
        """The longest measured length: past it the chunked graph's memory grows quadratically (its chunk starts
        are fixed only up to l_max), so the server never extrapolates beyond it."""
        return max(n for n, _ in self.points)

    def max_length(self, budget: float) -> int:
        env = self._env()
        best = 0
        for pl, _ in env:
            if self.peak(pl) <= budget:
                best = pl
        if best == env[-1][0]:
            lo, hi = best, best + 65_536
            while lo < hi:
                mid = (lo + hi + 1) // 2
                lo, hi = (mid, hi) if self.peak(mid) <= budget else (lo, mid - 1)
            best = lo
        return best


def _read(path: Path) -> str | None:
    try:
        return path.read_text().strip()
    except OSError:
        return None


def detect_limit(root: str = "/", env: dict | None = None) -> tuple[str, int]:
    """(source, bytes): the smallest of the visible limits."""
    env = os.environ if env is None else env
    r = Path(root)
    cands: list[tuple[str, int]] = []
    cg = _read(r / "proc/self/cgroup") or ""
    for line in cg.splitlines():
        if line.startswith("0::"):
            v = _read(r / "sys/fs/cgroup" / line[3:].lstrip("/") / "memory.max")
            if v and v != "max":
                cands.append(("cgroup_v2", int(v)))
    v1 = _read(r / "sys/fs/cgroup/memory/memory.limit_in_bytes")
    if v1 and int(v1) < UNLIMITED:
        cands.append(("cgroup_v1", int(v1)))
    if env.get("MAYAZ_MEM_LIMIT_MB"):
        cands.append(("env", int(env["MAYAZ_MEM_LIMIT_MB"]) << 20))
    if not cands and any(k.startswith("RENDER") for k in env):
        cands.append(("render_free_default", RENDER_FREE_MB << 20))
    mi = _read(r / "proc/meminfo") or ""
    for line in mi.splitlines():
        if line.startswith("MemTotal:"):
            cands.append(("meminfo_total", int(line.split()[1]) * 1024))
    if not cands:
        return "unknown", RENDER_FREE_MB << 20
    return min(cands, key=lambda c: c[1])


def token_cap(limit: int, overhead: float, model: MemModel | MemEnvelope, l_quality: int, l_hard: int,
              frac: float = 0.8, step: int = 64) -> tuple[int, str]:
    """(cap, basis): basis names the binding term (memory / quality / hard)."""
    l_mem = model.max_length(frac * limit - overhead)
    cap, basis = min((l_mem, "memory"), (l_quality, "quality"), (l_hard, "hard"), key=lambda c: c[0])
    return (cap // step) * step, basis


def render_lengths(t_cap: int, l_quality: int, step: int = STEP) -> tuple[int, int]:
    """(max_positions, max_tokens) of the length probe's validated render family within t_cap total tokens."""
    if t_cap < BASE_TOKENS:
        t = t_cap // step * step
        return min(l_quality, t), t
    pos = min(l_quality, max(BASE_TOKENS, (t_cap - OPTION_ROOM) // step * step))
    return pos, BASE_TOKENS if pos <= BASE_TOKENS else pos + OPTION_ROOM


def plan(limit: int, source: str, overhead: float, env: MemEnvelope | MemModel, l_quality: int, l_hard: int,
         frac: float = FRAC) -> dict:
    """The serving lengths for this box: total tokens within the memory budget (frac * limit - overhead, inverted
    through the measured envelope) and within the longest measured length, positions within the quality bound."""
    budget = frac * limit - overhead
    t_mem = env.max_length(budget)
    t_cap = min(t_mem, l_hard)
    pos, tokens = render_lengths(t_cap, l_quality)
    basis = "quality" if pos == l_quality else "hard" if t_mem >= l_hard else "memory"
    return {"limit_mb": round(limit / 2**20, 1), "limit_source": source, "budget_mb": round(budget / 2**20, 1),
            "overhead_mb": round(overhead / 2**20, 1), "mem_tokens": t_mem, "l_quality": l_quality, "l_hard": l_hard,
            "max_positions": pos, "max_tokens": tokens, "basis": basis, "tightened": 0}


def tightened(p: dict, l_quality: int) -> dict:
    """Watchdog: a request pushed the peak past the budget, so shrink the cap by 10% (never loosen)."""
    pos, tokens = render_lengths(int(p["max_tokens"] * 0.9), l_quality)
    return {**p, "max_positions": pos, "max_tokens": tokens, "basis": "watchdog", "tightened": p["tightened"] + 1}


def load_curve(path: Path, model: Path, allocator: str) -> tuple[MemEnvelope | None, str]:
    """The measured envelope (scripts/build_memcurve.py) if it was measured on this graph (same file size: same
    architecture and export) under this allocator policy; otherwise None and why."""
    import json
    if not Path(path).exists():
        return None, "no memcurve.json"
    c = json.loads(Path(path).read_text())
    size = Path(model).stat().st_size
    if size != c["graph_size_bytes"]:
        return None, f"graph size {size} != measured {c['graph_size_bytes']}"
    if c.get("allocator") != allocator:
        return None, f"measured under allocator {c.get('allocator')}, serving {allocator}"
    return MemEnvelope(tuple((int(n), float(b)) for n, b in c["points"]), float(c.get("margin", 0.10))), "ok"


def admit(tokens_rendered: int, option_tokens: int, min_state: int, cap: int) -> str:
    """serve / truncate_state_head / tournament / reject_413, after rendering and before ONNX Runtime."""
    if tokens_rendered <= cap:
        return "serve"
    if option_tokens + min_state <= cap:
        return "truncate_state_head"
    if min_state < cap:
        return "tournament"
    return "reject_413"


def vm_status(root: str = "/") -> dict[str, float]:
    """VmRSS / VmHWM of this process in MB."""
    out = {}
    for line in (_read(Path(root) / "proc/self/status") or "").splitlines():
        if line.startswith(("VmRSS", "VmHWM")):
            out[line.split(":")[0]] = int(line.split()[1]) / 1024
    return out
