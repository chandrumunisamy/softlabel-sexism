"""Train every configuration, choose settings on the dev split only, then report on test.

Run scripts/embed_edos.py first. Writes results/results.json and artifacts/head.npz.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from softlabel.data import load
from softlabel.head import best_threshold, fit_temperature, train_head
from softlabel.metrics import (
    bootstrap,
    brier_soft,
    ece,
    macro_f1,
    paired_bootstrap_f1,
    soft_cross_entropy,
    soft_kl,
)

S = load("data")
X = {k: np.load(f".cache/emb_{k}.npy") for k in S}
Y = {k: np.array(S[k].hard) for k in S}
P = {k: np.array(S[k].soft) for k in S}
C_GRID = [0.25, 1.0, 4.0, 16.0]


def evaluate(name, p_dev, p_test, extra=None, *, calibrated_test=None):
    thr = best_threshold(p_dev, Y["dev"])
    yhat = (p_test >= thr).astype(int)
    probability = p_test if calibrated_test is None else calibrated_test
    y, s = Y["test"], P["test"]
    unanimous = (s == 0) | (s == 1)
    r = {
        "name": name, "threshold": thr,
        "dev_macro_f1": macro_f1(Y["dev"], (p_dev >= thr).astype(int)),
        "test_macro_f1": macro_f1(y, yhat),
        "test_macro_f1_ci95": bootstrap(macro_f1, y, yhat),
        "test_macro_f1_at_0.5": macro_f1(y, (p_test >= 0.5).astype(int)),
        "test_accuracy": float((yhat == y).mean()),
        "test_macro_f1_unanimous": macro_f1(y[unanimous], yhat[unanimous]),
        "test_macro_f1_split_votes": macro_f1(y[~unanimous], yhat[~unanimous]),
        "test_soft_ce": soft_cross_entropy(probability, s),
        "test_soft_kl": soft_kl(probability, s),
        "test_brier_vs_annotators": brier_soft(probability, s),
        "test_ece": ece(probability, y),
        "test_corr_with_annotator_share": float(np.corrcoef(probability, s)[0, 1]),
        **(extra or {}),
    }
    print(f"{name:<34} dev F1 {r['dev_macro_f1']:.4f}  test F1 {r['test_macro_f1']:.4f} "
          f"[{r['test_macro_f1_ci95'][0]:.3f},{r['test_macro_f1_ci95'][1]:.3f}]  softCE {r['test_soft_ce']:.4f}  "
          f"KL {r['test_soft_kl']:.4f}  ECE {r['test_ece']:.4f}  r {r['test_corr_with_annotator_share']:.3f}")
    return r, yhat


results, preds = [], {}

# 1. majority-class baseline
n = len(Y["test"])
r, preds["majority"] = evaluate("majority class (never sexist)", np.zeros(len(Y["dev"])) + 0.243, np.zeros(n) + 0.243)
results.append(r)

# 2. TF-IDF + logistic regression (hard labels)
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

wv = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
cv = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3, sublinear_tf=True, max_features=200_000)
T = {k: hstack([wv.fit_transform(S[k].texts) if k == "train" else wv.transform(S[k].texts),
                cv.fit_transform(S[k].texts) if k == "train" else cv.transform(S[k].texts)]).tocsr() for k in ("train", "dev", "test")}
best = None
for c in C_GRID:
    m = LogisticRegression(C=c, max_iter=3000).fit(T["train"], Y["train"])
    pd_ = m.predict_proba(T["dev"])[:, 1]
    f = macro_f1(Y["dev"], (pd_ >= best_threshold(pd_, Y["dev"])).astype(int))
    if best is None or f > best[0]:
        best = (f, c, m)
_, c, m = best
r, preds["tfidf"] = evaluate("TF-IDF + LR (hard labels)", m.predict_proba(T["dev"])[:, 1], m.predict_proba(T["test"])[:, 1], {"C": c})
results.append(r)

# 3. frozen multilingual encoder + LR head, three training targets
heads = {}
for alpha, label in [(0.0, "hard labels (CE)"), (0.7, "mixed 0.7 soft + 0.3 hard"), (1.0, "soft labels (KL)")]:
    best = None
    t0 = time.time()
    for c in C_GRID:
        h = train_head(X["train"], Y["train"], P["train"], alpha=alpha, c=c)
        pd_ = h.predict_proba(X["dev"])
        f = macro_f1(Y["dev"], (pd_ >= best_threshold(pd_, Y["dev"])).astype(int))
        if best is None or f > best[0]:
            best = (f, c, h)
    _, c, h = best
    name = f"Encoder + LR, {label}"
    r, preds[name] = evaluate(name, h.predict_proba(X["dev"]), h.predict_proba(X["test"]),
                              {"C": c, "alpha": alpha, "train_seconds_grid": round(time.time() - t0, 1)})
    results.append(r)
    heads[name] = (h, r)
    # Fit temperature on dev for probability metrics. Keep the raw decision threshold.
    t = fit_temperature(h, X["dev"], P["dev"])
    h.temperature = t
    raw_test, calibrated_test = h.label_proba(X["test"])
    r2, _ = evaluate(name + f", T={t}", h.label_proba(X["dev"])[0], raw_test,
                     {"C": c, "alpha": alpha, "temperature": t}, calibrated_test=calibrated_test)
    results.append(r2)
    h.temperature = 1.0

# paired comparisons on test macro-F1
base = preds["Encoder + LR, hard labels (CE)"]
comparisons = {}
for k, pk in preds.items():
    if k != "Encoder + LR, hard labels (CE)":
        d, lo, hi = paired_bootstrap_f1(Y["test"], base, pk)
        comparisons[f"{k} minus hard-label head"] = {"diff": d, "ci95": [lo, hi]}
        print(f"  {k:<40} vs hard head: {d:+.4f} [{lo:+.4f}, {hi:+.4f}]")

# choose the model to ship using DEV macro-F1 only (never test)
ship_name, (ship, ship_r) = max(heads.items(), key=lambda kv: kv[1][1]["dev_macro_f1"])
ship.threshold = ship_r["threshold"]
ship.temperature = fit_temperature(ship, X["dev"], P["dev"])
ship.meta.update({"name": ship_name, "encoder": "granite-embedding-multilingual-278m-f16.gguf",
                  "selected_by": "dev macro-F1", "trained_on": "EDOS train (14,000 posts)"})
Path("artifacts").mkdir(exist_ok=True)
ship.save("artifacts/head.npz")
print("shipped:", ship_name, "threshold", ship.threshold, "T", ship.temperature)

Path("results").mkdir(exist_ok=True)
Path("results/results.json").write_text(json.dumps(
    {"splits": {k: len(S[k].ids) for k in S}, "results": results, "paired_vs_hard_head": comparisons,
     "shipped": ship_name}, indent=2))
