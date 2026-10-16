"""scripts/noul_prior.py: threshold fit on balanced accuracy, ties toward 0, paired gain."""
import importlib.util
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("noul_prior", ROOT / "scripts/noul_prior.py")
NP = importlib.util.module_from_spec(spec)
spec.loader.exec_module(NP)


def test_fit_beta_removes_a_yes_prior():
    rng = np.random.default_rng(0)
    gold = rng.integers(0, 2, 2000)
    delta = np.where(gold == 1, 1.0, -1.0) + rng.normal(0, 1, 2000) + 1.5  # every logit pushed toward "true"
    beta = NP.fit_beta(delta, gold)
    assert 1.0 <= beta <= 2.0
    assert NP.balanced_accuracy(gold, NP._predict(delta, beta)) > NP.balanced_accuracy(gold, NP._predict(delta, 0))


def test_fit_beta_ties_go_to_zero():
    gold = np.array([0, 1])
    assert NP.fit_beta(np.array([-5.0, 5.0]), gold) == 0.0


def test_paired_gain_counts_items():
    gold = np.array([1, 0, 0, 1])
    g = NP.paired_gain(gold, np.array([1, 1, 1, 1]), np.array([1, 0, 1, 1]))
    assert g["items"] == 1 and g["ci95"][0] <= 0.25 <= g["ci95"][1]


def test_noul_prior_never_reads_calib_holdout_test_or_jevbench():
    src = (ROOT / "scripts/noul_prior.py").read_text()
    for banned in ("calib_dev", "holdout", "test.jsonl", "jevbench"):
        assert banned not in src
