"""Metrics. Hard: macro-F1 (the official EDOS Task A metric). Soft: how well the
predicted probability matches the share of annotators who said "sexist"."""
from __future__ import annotations

import numpy as np


def macro_f1(y: np.ndarray, yhat: np.ndarray) -> float:
    y, yhat = np.asarray(y), np.asarray(yhat)
    f1s = []
    for c in (0, 1):
        tp = np.sum((yhat == c) & (y == c))
        fp = np.sum((yhat == c) & (y != c))
        fn = np.sum((yhat != c) & (y == c))
        f1s.append(0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
    return float(np.mean(f1s))


def soft_cross_entropy(p: np.ndarray, soft: np.ndarray) -> float:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return float(-np.mean(soft * np.log(p) + (1 - soft) * np.log(1 - p)))


def entropy(q: np.ndarray) -> np.ndarray:
    q = np.clip(q, 1e-12, 1 - 1e-12)
    return -(q * np.log(q) + (1 - q) * np.log(1 - q))


def soft_kl(p: np.ndarray, soft: np.ndarray) -> float:
    """KL(annotators || model) = soft cross-entropy - entropy of the annotator distribution."""
    s = np.asarray(soft, dtype=float)
    h = np.where((s == 0) | (s == 1), 0.0, entropy(s))
    return soft_cross_entropy(p, s) - float(np.mean(h))


def brier_soft(p: np.ndarray, soft: np.ndarray) -> float:
    return float(np.mean((np.asarray(p) - np.asarray(soft)) ** 2))


def ece(p: np.ndarray, y: np.ndarray, bins: int = 10) -> float:
    """Expected calibration error for the positive class against hard labels."""
    p, y = np.asarray(p), np.asarray(y)
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, bins - 1)
    total = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            total += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(total)


def bootstrap(fn, *arrays, n: int = 2000, seed: int = 0) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    k = len(arrays[0])
    vals = sorted(fn(*[a[idx] for a in arrays]) for idx in (rng.integers(0, k, k) for _ in range(n)))
    return float(vals[int(0.025 * n)]), float(vals[int(0.975 * n) - 1])


def paired_bootstrap_f1(y, yhat_a, yhat_b, n: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    """Macro-F1(B) - Macro-F1(A) with a 95% CI, resampling the same posts for both."""
    y, a, b = map(np.asarray, (y, yhat_a, yhat_b))
    rng = np.random.default_rng(seed)
    k = len(y)
    d = []
    for _ in range(n):
        i = rng.integers(0, k, k)
        d.append(macro_f1(y[i], b[i]) - macro_f1(y[i], a[i]))
    d.sort()
    return macro_f1(y, b) - macro_f1(y, a), float(d[int(0.025 * n)]), float(d[int(0.975 * n) - 1])
