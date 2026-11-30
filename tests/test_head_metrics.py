import numpy as np
import pytest

from softlabel.head import Head, best_threshold, fit_temperature, train_head
from softlabel.metrics import brier_soft, ece, macro_f1, paired_bootstrap_f1, soft_cross_entropy, soft_kl


def test_macro_f1_matches_sklearn():
    from sklearn.metrics import f1_score

    rng = np.random.default_rng(0)
    y, yhat = rng.integers(0, 2, 500), rng.integers(0, 2, 500)
    assert macro_f1(y, yhat) == pytest.approx(f1_score(y, yhat, average="macro"))


def test_soft_metrics():
    s = np.array([0, 1 / 3, 2 / 3, 1])
    assert soft_kl(s, s) == pytest.approx(0, abs=1e-5)  # perfect match: KL = 0
    assert soft_kl(np.full(4, 0.5), s) > 0
    assert soft_cross_entropy(s, s) == pytest.approx(np.mean([0, 0.6365, 0.6365, 0]), abs=1e-3)
    assert brier_soft(s, s) == 0
    assert ece(np.array([0.9, 0.9, 0.1, 0.1]), np.array([1, 1, 0, 0])) == pytest.approx(0.1)


def test_soft_target_trick_equals_soft_cross_entropy():
    """Two weighted copies per example == logistic regression on soft targets.
    Check it against direct gradient descent on the soft cross-entropy."""
    rng = np.random.default_rng(1)
    x = rng.normal(size=(300, 5))
    true_p = 1 / (1 + np.exp(-(x @ np.array([1.5, -1, 0.5, 0, 0]))))
    soft = np.round(true_p * 3) / 3
    h = train_head(x, (soft > 0.5).astype(float), soft, alpha=1.0, c=1e6)
    w, b = np.zeros(5), 0.0
    for _ in range(20000):
        p = 1 / (1 + np.exp(-(x @ w + b)))
        g = p - soft
        w -= 0.5 * x.T @ g / len(x)
        b -= 0.5 * g.mean()
    assert np.allclose(h.coef, w, atol=0.02) and h.intercept == pytest.approx(b, abs=0.02)


def test_alpha_zero_is_plain_logistic_regression():
    from sklearn.linear_model import LogisticRegression

    rng = np.random.default_rng(2)
    x = rng.normal(size=(200, 4))
    y = (x[:, 0] + 0.3 * rng.normal(size=200) > 0).astype(float)
    h = train_head(x, y, np.full(200, 0.5), alpha=0.0, c=1.0)
    ref = LogisticRegression(C=1.0, max_iter=2000).fit(x, y)
    # the weighted-duplicate trick drops zero-weight copies, leaving exactly the hard-label problem
    assert np.allclose(h.coef, ref.coef_[0], atol=1e-3)


def test_threshold_temperature_and_save(tmp_path):
    rng = np.random.default_rng(3)
    x = rng.normal(size=(400, 3))
    soft = np.clip(np.round(1 / (1 + np.exp(-2 * x[:, 0])) * 3) / 3, 0, 1)
    y = (soft > 0.5).astype(int)
    h = train_head(x, y, soft, alpha=0.7)
    p = h.predict_proba(x)
    t = best_threshold(p, y)
    assert macro_f1(y, (p >= t).astype(int)) >= macro_f1(y, (p >= 0.5).astype(int))
    assert 0.5 <= fit_temperature(h, x, soft) <= 2.5
    h.threshold, h.temperature = t, 1.3
    h.save(tmp_path / "h.npz")
    h2 = Head.load(tmp_path / "h.npz")
    assert np.allclose(h2.predict_proba(x), h.predict_proba(x)) and h2.threshold == t and h2.meta["alpha"] == 0.7


def test_paired_bootstrap():
    y = np.array([0, 1] * 100)
    d, lo, hi = paired_bootstrap_f1(y, 1 - y, y)
    assert d == pytest.approx(1.0) and lo <= d <= hi


def test_frozen_head_uses_raw_threshold_after_calibration():
    head = Head(np.array([1.0]), 0.0, threshold=0.57, temperature=2.0)
    x = np.array([[0.4]])
    raw, calibrated = head.label_proba(x)
    assert raw[0] >= head.threshold > calibrated[0]
    assert head.predict(x).tolist() == [1]
