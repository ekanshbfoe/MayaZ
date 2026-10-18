"""mayaz.teachers.calibrate: Phase 1b teacher calibration (temperature, bias + temperature, negation pairing,
ensemble weight, cross-fitting that never fits on the fold it labels)."""
import numpy as np
import pytest

from mayaz.teachers import calibrate as C


def _sig(x):
    return 1 / (1 + np.exp(-x))


def test_fit_temperature_recovers_a_known_temperature():
    rng = np.random.default_rng(0)
    z = rng.normal(0, 3, (6000, 3))
    p = np.exp(z / 2.5)
    p /= p.sum(1, keepdims=True)
    y = np.array([rng.choice(3, p=r) for r in p])
    assert C.fit_temperature(z, y) == pytest.approx(2.5, rel=0.08)


def test_fit_bias_temp_recovers_a_yes_lean():
    rng = np.random.default_rng(1)
    z = rng.normal(0, 2, 20000)
    y = (rng.random(20000) < _sig((z - 1.2) / 1.5)).astype(int)
    T, b = C.fit_bias_temp(z, y)
    assert T == pytest.approx(1.5, rel=0.08) and b == pytest.approx(1.2, abs=0.1)
    p = C.apply_bias_temp(z, T, b)
    assert abs(p.mean() - y.mean()) < 0.01


def test_fit_bias_temp_converges_on_wide_llm_logits():
    """Qwen's yes-minus-no logits span about +-40; plain Newton from slope 1 saturates and diverged to T ~ 0."""
    rng = np.random.default_rng(2)
    z = rng.normal(0, 20, 4000)
    y = (rng.random(4000) < _sig((z - 6.0) / 12.0)).astype(int)
    T, b = C.fit_bias_temp(z, y)
    assert T == pytest.approx(12.0, rel=0.15) and b == pytest.approx(6.0, abs=1.5)


def test_negation_combine_cancels_a_constant_yes_lean():
    content = np.array([2.0, -1.0, 0.0])
    lean = 1.7  # the model says "Yes" more to both prompts by the same amount
    z_std, z_neg = content + lean, -content + lean
    assert np.allclose(C.negation_combine(z_std, z_neg), content)


def test_ensemble_weight_prefers_the_better_teacher():
    rng = np.random.default_rng(2)
    truth = rng.normal(0, 2, 5000)
    y = (rng.random(5000) < _sig(truth)).astype(int)
    good, bad = truth + rng.normal(0, 0.3, 5000), rng.normal(0, 2, 5000)
    assert C.fit_ensemble_weight(good, bad, y) >= 0.8
    assert C.fit_ensemble_weight(bad, good, y) <= 0.2


def test_crossfit_apply_never_fits_on_the_fold_it_labels():
    folds = np.repeat(np.arange(5), 10)
    x = np.arange(50.0)
    seen = []

    def fit(idx):
        seen.append(set(idx.tolist()))
        return idx

    def apply(params, idx):
        assert not set(idx.tolist()) & set(params.tolist())
        return x[idx] * 0 + len(params)

    out = C.crossfit_apply(folds, fit, apply)
    assert len(seen) == 5 and all(len(s) == 40 for s in seen) and np.all(out == 40)


def test_ece_is_zero_for_a_perfectly_calibrated_constant():
    p = np.full(1000, 0.7)
    y = np.r_[np.ones(700), np.zeros(300)].astype(int)
    assert C.ece_binary(p, y) == pytest.approx(0.0, abs=1e-9)


def test_top_label_ece_and_balanced_accuracy():
    p = np.array([[0.8, 0.1, 0.1]] * 10)
    y = np.array([0] * 8 + [1, 2])
    assert C.ece_top(p, y) == pytest.approx(0.0, abs=1e-9)
    assert C.balanced_accuracy(np.array([0, 0, 0, 1]), np.array([0, 0, 1, 1])) == pytest.approx(0.75)
