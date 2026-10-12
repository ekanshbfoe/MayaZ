import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from compare_heldout import paired  # noqa: E402


def test_paired_identical_runs_have_zero_gain():
    a = np.array([1, 0, 1, 1, 0] * 40)
    r = paired(a, a.copy(), n_boot=500)
    assert r["gain"] == r["gain_lo"] == r["gain_hi"] == 0.0


def test_paired_clear_gain_has_positive_lower_bound():
    rng = np.random.default_rng(0)
    a = (rng.random(2000) < 0.70).astype(int)
    b = np.where(rng.random(2000) < 0.5, 1, a)  # b fixes about half of a's errors
    r = paired(a, b, n_boot=2000)
    assert r["gain"] > 0.1 and r["gain_lo"] > 0 and r["gain_lo"] <= r["gain"] <= r["gain_hi"]
