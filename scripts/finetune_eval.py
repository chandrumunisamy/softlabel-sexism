"""Fine-tune MiniLM with alpha in {0, 0.7, 1}; choose epoch, threshold and temperature on
dev only; report on test. Appends to results/results.json and saves predictions."""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from softlabel.data import download, load
from softlabel.finetune import predict_logits, train
from softlabel.head import best_threshold
from softlabel.metrics import (
    bootstrap,
    brier_soft,
    ece,
    macro_f1,
    paired_bootstrap_f1,
    soft_cross_entropy,
    soft_kl,
)

MODEL = sys.argv[1] if len(sys.argv) > 1 else "models/all-MiniLM-L6-v2"
EPOCHS = int(sys.argv[2]) if len(sys.argv) > 2 else 3
SEED = int(sys.argv[3]) if len(sys.argv) > 3 else 0
SAVE_ALPHA = float(sys.argv[4]) if len(sys.argv) > 4 else None  # also save this config's best-epoch model
torch.set_num_threads(4)
download("data")
Path(".cache").mkdir(exist_ok=True)
Path("results").mkdir(exist_ok=True)
S = load("data")
Y = {k: np.array(S[k].hard) for k in S}
P = {k: np.array(S[k].soft) for k in S}


def sig(z):
    return 1 / (1 + np.exp(-z))


def fit_t(z, soft):
    best = (np.inf, 1.0)
    for t in np.round(np.arange(0.5, 2.51, 0.05), 2):
        best = min(best, (soft_cross_entropy(sig(z / t), soft), float(t)))
    return best[1]


out = {}
CONFIGS = [(0.0, "hard labels (CE)"), (0.7, "mixed 0.7 soft + 0.3 hard"), (1.0, "soft labels (KL)")]
if SAVE_ALPHA is not None and len(sys.argv) > 5 and sys.argv[5] == "--only":
    CONFIGS = [c for c in CONFIGS if c[0] == SAVE_ALPHA]
for alpha, label in CONFIGS:
    name = f"Fine-tuned MiniLM, {label}"
    per_epoch = {}

    def on_epoch(ep, model, tok, per_epoch=per_epoch):
        zd = predict_logits(model, tok, S["dev"].texts)
        thr = best_threshold(sig(zd), Y["dev"])
        per_epoch[ep] = {"dev_f1": macro_f1(Y["dev"], (sig(zd) >= thr).astype(int)), "thr": thr, "zd": zd,
                         "zt": predict_logits(model, tok, S["test"].texts)}
        print(f"    dev macro-F1 {per_epoch[ep]['dev_f1']:.4f} (thr {thr})", flush=True)

    t0 = time.time()
    def save_cb(ep, model, tok, per_epoch=per_epoch, alpha=alpha):
        on_epoch(ep, model, tok)
        best_ep = max(per_epoch, key=lambda k: per_epoch[k]["dev_f1"])
        if SAVE_ALPHA == alpha and best_ep == ep:  # keep the dev-best epoch on disk
            from softlabel.predictor import save_finetuned

            save_finetuned(model, tok, "artifacts/minilm-softlabel", meta={"alpha": alpha, "epoch": ep, "seed": SEED})

    train(MODEL, S["train"].texts, Y["train"], P["train"], alpha, epochs=EPOCHS, seed=SEED, on_epoch=save_cb)
    ep = max(per_epoch, key=lambda e: per_epoch[e]["dev_f1"])  # epoch chosen on dev
    e = per_epoch[ep]
    t = fit_t(e["zd"], P["dev"])
    raw = sig(e["zt"])
    yhat = (raw >= e["thr"]).astype(int)
    for temp_name, temp in [("", 1.0), (f", T={t}", t)]:
        p = sig(e["zt"] / temp)
        y, s = Y["test"], P["test"]
        un = (s == 0) | (s == 1)
        r = {"name": name + temp_name, "alpha": alpha, "epoch": ep, "threshold": e["thr"], "temperature": temp,
             "dev_macro_f1": e["dev_f1"], "test_macro_f1": macro_f1(y, yhat), "test_macro_f1_ci95": bootstrap(macro_f1, y, yhat),
             "test_macro_f1_at_0.5": macro_f1(y, (raw >= 0.5).astype(int)), "test_accuracy": float((yhat == y).mean()),
             "test_macro_f1_unanimous": macro_f1(y[un], yhat[un]), "test_macro_f1_split_votes": macro_f1(y[~un], yhat[~un]),
             "test_soft_ce": soft_cross_entropy(p, s), "test_soft_kl": soft_kl(p, s), "test_brier_vs_annotators": brier_soft(p, s),
             "test_ece": ece(p, y), "test_corr_with_annotator_share": float(np.corrcoef(p, s)[0, 1]),
             "train_minutes": round((time.time() - t0) / 60, 1)}
        print(f"{r['name']:<52} ep {ep} test F1 {r['test_macro_f1']:.4f} [{r['test_macro_f1_ci95'][0]:.3f},"
              f"{r['test_macro_f1_ci95'][1]:.3f}] softCE {r['test_soft_ce']:.4f} KL {r['test_soft_kl']:.4f} "
              f"ECE {r['test_ece']:.4f} r {r['test_corr_with_annotator_share']:.3f}", flush=True)
        out.setdefault("results", []).append(r)
    out.setdefault("preds", {})[name] = yhat.tolist()
    np.save(f".cache/ft_logits_test_alpha{alpha}_seed{SEED}.npy", e["zt"])
    np.save(f".cache/ft_logits_dev_alpha{alpha}_seed{SEED}.npy", e["zd"])
    if SAVE_ALPHA == alpha:
        from softlabel.predictor import write_calibration

        write_calibration("artifacts/minilm-softlabel", threshold=e["thr"], temperature=t, dev_macro_f1=e["dev_f1"])

comp = {}
base = np.array(out["preds"].get("Fine-tuned MiniLM, hard labels (CE)", []))
for k, v in (out["preds"].items() if len(base) else []):
    if "hard labels" not in k:
        d, lo, hi = paired_bootstrap_f1(Y["test"], base, np.array(v))
        comp[f"{k} minus fine-tuned hard"] = {"diff": d, "ci95": [lo, hi]}
        print(f"  {k} vs fine-tuned hard: {d:+.4f} [{lo:+.4f}, {hi:+.4f}]")
Path(f"results/finetune_seed{SEED}{'_only' if len(CONFIGS) == 1 else ''}.json").write_text(json.dumps({"model": MODEL, "epochs_max": EPOCHS, "seed": SEED, "results": out["results"],
                                                      "paired_vs_finetuned_hard": comp}, indent=2))
