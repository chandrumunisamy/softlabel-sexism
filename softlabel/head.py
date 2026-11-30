"""Classifier heads on top of frozen sentence embeddings.

The key idea (same as the author's EXIST 2026 paper): train on the *distribution* of
annotator votes, not only on the majority label.

EDOS has 3 annotators per post, so the share of annotators who said "sexist" is
0, 1/3, 2/3 or 1. Logistic regression with soft targets is implemented by giving
every post two weighted copies: one labelled sexist with weight w1, one labelled
not-sexist with weight w0. With w1 = p and w0 = 1 - p this minimises the cross-entropy
to the annotator distribution, which equals KL(annotators || model) plus a constant.

Mixing with the hard label, w1 = alpha * p + (1 - alpha) * y, mirrors the paper's
alpha * L_KL + beta * L_CE objective.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression


@dataclass
class Head:
    coef: np.ndarray
    intercept: float
    threshold: float = 0.5
    temperature: float = 1.0
    meta: dict | None = None

    def raw_logits(self, x: np.ndarray) -> np.ndarray:
        return x @ self.coef + self.intercept

    def logits(self, x: np.ndarray) -> np.ndarray:
        return self.raw_logits(x) / self.temperature

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-self.logits(x)))

    def predict(self, x: np.ndarray) -> np.ndarray:
        return (self.label_proba(x)[0] >= self.threshold).astype(int)

    def label_proba(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        z = self.raw_logits(x)
        return 1 / (1 + np.exp(-z)), 1 / (1 + np.exp(-z / self.temperature))

    def save(self, path: str | Path) -> None:
        import json

        np.savez(path, coef=self.coef, intercept=self.intercept, threshold=self.threshold,
                 temperature=self.temperature, meta=json.dumps(self.meta or {}))

    @classmethod
    def load(cls, path: str | Path) -> Head:
        import json

        z = np.load(path, allow_pickle=False)
        return cls(z["coef"], float(z["intercept"]), float(z["threshold"]), float(z["temperature"]),
                   json.loads(str(z["meta"])))


def train_head(x: np.ndarray, hard: np.ndarray, soft: np.ndarray, alpha: float, c: float = 1.0,
               max_iter: int = 2000) -> Head:
    """alpha = 0: hard labels only (plain cross-entropy). alpha = 1: soft labels only."""
    target = alpha * soft + (1 - alpha) * hard  # in [0, 1]
    xx = np.vstack([x, x])
    yy = np.concatenate([np.ones(len(x)), np.zeros(len(x))])
    ww = np.concatenate([target, 1 - target])
    keep = ww > 0
    lr = LogisticRegression(C=c, max_iter=max_iter)
    lr.fit(xx[keep], yy[keep], sample_weight=ww[keep])
    return Head(lr.coef_[0].astype(np.float32), float(lr.intercept_[0]), meta={"alpha": alpha, "C": c})


def fit_temperature(head: Head, x: np.ndarray, soft: np.ndarray) -> float:
    """Pick T on held-out data to minimise soft cross-entropy (grid search, easy to explain)."""
    z = head.raw_logits(x)
    best = (np.inf, 1.0)
    for t in np.round(np.arange(0.5, 2.51, 0.05), 2):
        p = np.clip(1 / (1 + np.exp(-z / t)), 1e-6, 1 - 1e-6)
        ce = -np.mean(soft * np.log(p) + (1 - soft) * np.log(1 - p))
        best = min(best, (ce, float(t)))
    return best[1]


def best_threshold(p: np.ndarray, y: np.ndarray) -> float:
    from .metrics import macro_f1

    grid = np.round(np.arange(0.05, 0.951, 0.01), 2)
    scores = [macro_f1(y, (p >= t).astype(int)) for t in grid]
    return float(grid[int(np.argmax(scores))])
