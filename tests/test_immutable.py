"""V2 rule §6: evaluators and scoring harnesses are read-only. Every file in research/IMMUTABLE.sha256 must match."""
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "research" / "IMMUTABLE.sha256"


def _entries() -> list[tuple[str, str]]:
    out = []
    for line in MANIFEST.read_text().splitlines():
        if line.strip() and not line.startswith("#"):
            digest, path = line.split(maxsplit=1)
            out.append((digest, path.strip()))
    return out


def test_manifest_lists_the_evaluators():
    paths = {p for _, p in _entries()}
    assert {"scripts/jevbench_report.py", "scripts/score_predictions.py", "src/mayaz/eval/metrics.py"} <= paths


def test_evaluators_unchanged():
    changed = [p for d, p in _entries()
               if (ROOT / p).exists() and hashlib.sha256((ROOT / p).read_bytes()).hexdigest() != d]
    missing = [p for _, p in _entries() if not (ROOT / p).exists() and not p.startswith("data/")]
    assert not changed, f"immutable evaluator files changed: {changed}"
    assert not missing, f"immutable evaluator files missing: {missing}"
