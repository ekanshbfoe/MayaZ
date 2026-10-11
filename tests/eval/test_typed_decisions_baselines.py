"""Our metric code must reproduce the typed-decisions card's Uniform row (KL 0.444, Brier 0.238)."""
from pathlib import Path

import numpy as np
import pytest

from mayaz.eval.metrics import brier, kl_from_gold
from mayaz.eval.typed_decisions import load_decisions

RAW = Path(__file__).resolve().parents[2] / "data/raw/typed_decisions/test.parquet"


@pytest.mark.slow
def test_uniform_baseline_matches_card():
    if not RAW.exists():
        pytest.skip("run scripts/fetch_raw.py first")
    ds = load_decisions(RAW)
    assert len(ds) == 2000
    for x in ds:
        x.pred = np.full(len(x.keys), 1 / len(x.keys))
    assert kl_from_gold(ds) == pytest.approx(0.444, abs=5e-4)
    assert brier(ds) == pytest.approx(0.238, abs=5e-4)
