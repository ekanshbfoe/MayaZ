"""Phase 1b teacher calibration (rev. 3 roadmap, engineer decision 2026-10-17). numpy only, runs locally on CPU.

- fit_temperature: one temperature for multi-class logits (DeBERTa, per task, on the fold's held-out `cal` split).
- negation_combine: Qwen scores each item with a standard prompt ("does it hold?") and a negated one ("is it false?");
  z = (z_std - z_neg) / 2 keeps the content and cancels any lean toward "Yes" that does not depend on the content.
- fit_bias_temp / apply_bias_temp: p(yes) = sigmoid((z - b) / T), the per-class bias subtraction plus temperature,
  fitted by logistic regression on gold.
- fit_ensemble_weight: z = w * z_a + (1 - w) * z_b, w on a 0.1 grid by NLL.
- crossfit_apply: fit on every fold but k, apply to fold k, so no label comes from parameters fitted on its own item.
"""
from __future__ import annotations

from collections.abc import Callable

import numpy as np

W_GRID = np.round(np.linspace(0, 1, 11), 2)


def _log_softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(-1, keepdims=True)
    return z - np.log(np.exp(z).sum(-1, keepdims=True))


def _nll_binary(z: np.ndarray, y: np.ndarray) -> float:
    return float(np.mean(np.logaddexp(0, -z) * y + np.logaddexp(0, z) * (1 - y)))


def fit_temperature(z: np.ndarray, y: np.ndarray, lo: float = 0.05, hi: float = 20.0) -> float:
    """Temperature minimising the NLL of softmax(z / T) on labels y (golden-section search on log T)."""
    z, y = np.asarray(z, np.float64), np.asarray(y)

    def nll(log_t: float) -> float:
        return float(-_log_softmax(z / np.exp(log_t))[np.arange(len(y)), y].mean())

    a, b = np.log(lo), np.log(hi)
    g = (np.sqrt(5) - 1) / 2
    c, d = b - g * (b - a), a + g * (b - a)
    for _ in range(80):
        if nll(c) < nll(d):
            b, d = d, c
            c = b - g * (b - a)
        else:
            a, c = c, d
            d = a + g * (b - a)
    return float(np.exp((a + b) / 2))


def fit_bias_temp(z: np.ndarray, y: np.ndarray, iters: int = 50) -> tuple[float, float]:
    """(T, b) of p(yes) = sigmoid((z - b) / T) by Newton's method on the logistic NLL (z: yes-minus-no logit, y: 1 =
    gold yes). T > 0 is enforced; a non-positive slope (a useless teacher) raises. z is standardised first and every
    Newton step is backtracked until the NLL does not rise: LLM logits span +-40, where an undamped step from slope 1
    saturates the sigmoid and diverges."""
    z, y = np.asarray(z, np.float64), np.asarray(y, np.float64)
    mu, sd = z.mean(), max(z.std(), 1e-12)
    x = np.stack([(z - mu) / sd, np.ones_like(z)], 1)

    def nll(w):
        s = x @ w
        return float(np.sum(np.logaddexp(0, s) - y * s))

    w = np.array([1.0, 0.0])
    cur = nll(w)
    for _ in range(iters):
        p = 1 / (1 + np.exp(-x @ w))
        grad = x.T @ (p - y)
        h = (x * (p * (1 - p))[:, None]).T @ x + 1e-9 * np.eye(2)
        step = np.linalg.solve(h, grad)
        t = 1.0
        while nll(w - t * step) > cur and t > 1e-6:
            t /= 2
        w = w - t * step
        new = nll(w)
        if abs(cur - new) < 1e-12 * max(1.0, abs(cur)) or np.abs(t * step).max() < 1e-10:
            break
        cur = new
    a, c = w[0] / sd, w[1] - w[0] * mu / sd  # back to raw z: logit = a * z + c
    if a <= 0:
        raise ValueError(f"teacher score anti- or un-correlated with gold (slope {a:.3g})")
    return float(1 / a), float(-c / a)


def apply_bias_temp(z: np.ndarray, T: float, b: float) -> np.ndarray:
    return 1 / (1 + np.exp(-(np.asarray(z, np.float64) - b) / T))


def negation_combine(z_std: np.ndarray, z_neg: np.ndarray) -> np.ndarray:
    return (np.asarray(z_std, np.float64) - np.asarray(z_neg, np.float64)) / 2


def fit_ensemble_weight(z_a: np.ndarray, z_b: np.ndarray, y: np.ndarray) -> float:
    """Weight of teacher a in z = w * z_a + (1 - w) * z_b (calibrated binary logits), minimising NLL on y."""
    z_a, z_b = np.asarray(z_a, np.float64), np.asarray(z_b, np.float64)
    nll = [_nll_binary(w * z_a + (1 - w) * z_b, np.asarray(y)) for w in W_GRID]
    return float(W_GRID[int(np.argmin(nll))])


def crossfit_apply(folds: np.ndarray, fit: Callable[[np.ndarray], object],
                   apply: Callable[[object, np.ndarray], np.ndarray]) -> np.ndarray:
    """For each fold k: params = fit(indices not in k); out[k] = apply(params, indices in k)."""
    folds = np.asarray(folds)
    out = np.empty(len(folds), np.float64)
    for k in np.unique(folds):
        held = np.flatnonzero(folds == k)
        out[held] = apply(fit(np.flatnonzero(folds != k)), held)
    return out


def ece_binary(p: np.ndarray, y: np.ndarray, bins: int = 15) -> float:
    """Expected calibration error of p(yes) against y, on the confidence of the predicted class."""
    p, y = np.asarray(p, np.float64), np.asarray(y)
    conf = np.maximum(p, 1 - p)
    correct = (p >= 0.5) == (y == 1)
    idx = np.minimum((conf - 0.5) * 2 * bins, bins - 1).astype(int)
    return float(sum(abs(conf[idx == i].mean() - correct[idx == i].mean()) * (idx == i).mean()
                     for i in range(bins) if (idx == i).any()))


def ece_top(p: np.ndarray, y: np.ndarray, bins: int = 15) -> float:
    """Top-label expected calibration error of class distributions p [n, C] against labels y."""
    p, y = np.asarray(p, np.float64), np.asarray(y)
    conf, pred = p.max(1), p.argmax(1)
    idx = np.minimum((conf * bins).astype(int), bins - 1)
    return float(sum(abs(conf[idx == i].mean() - (pred[idx == i] == y[idx == i]).mean()) * (idx == i).mean()
                     for i in range(bins) if (idx == i).any()))


def balanced_accuracy(pred: np.ndarray, y: np.ndarray) -> float:
    pred, y = np.asarray(pred), np.asarray(y)
    return float(np.mean([(pred[y == c] == c).mean() for c in np.unique(y)]))
