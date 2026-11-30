"""Builds RESULTS.md from results/*.json, so no number is copied by hand."""
import json
import statistics
from pathlib import Path

R = Path("results")
COLS = [("test_macro_f1", "Macro-F1"), ("test_accuracy", "Accuracy"), ("test_macro_f1_unanimous", "F1 unanimous"),
        ("test_macro_f1_split_votes", "F1 split votes"), ("test_soft_ce", "Soft CE ↓"), ("test_soft_kl", "KL ↓"),
        ("test_ece", "ECE ↓"), ("test_corr_with_annotator_share", "Corr. with vote share")]


def row(r):
    lo, hi = r["test_macro_f1_ci95"]
    cells = [f"{r['test_macro_f1']:.3f} [{lo:.3f}, {hi:.3f}]"] + [f"{r[k]:.3f}" for k, _ in COLS[1:]]
    return f"| {r['name']} | {r['dev_macro_f1']:.3f} | " + " | ".join(cells) + " |"


head = "| System | Dev macro-F1 | " + " | ".join(n for _, n in COLS) + " |\n" + "|---" * (len(COLS) + 2) + "|"
out = ["# Results", "", "All numbers below are produced by `scripts/train_eval.py`, `scripts/finetune_eval.py` and this script.",
       "EDOS Task A (binary sexism), official splits: 14,000 train / 2,000 dev / 4,000 test posts, 3 annotators per post.",
       "Thresholds, temperatures, regularisation and epochs are chosen on **dev only**. Test is used once per configuration.",
       "Hard-label metrics use the raw score and dev-selected threshold at every temperature. Probability metrics use the probability after scaling.",
       "In the historical result files, calibrated rows reuse the decision metrics from the paired T = 1 row under this rule.",
       "Macro-F1 brackets are 95% bootstrap intervals over test posts.", ""]

frozen = json.loads((R / "results.json").read_text())
out += ["## 1. Frozen encoder + logistic regression (and baselines)", "",
        "Encoder: granite-embedding-multilingual 278M (XLM-RoBERTa architecture), GGUF F16 via llama.cpp, vectors not fine-tuned.", "",
        head] + [row(r) for r in frozen["results"]]
out += ["", "Paired difference in test macro-F1 against the frozen hard-label head:", ""]
out += [f"- {k}: {v['diff']:+.4f} (95% CI {v['ci95'][0]:+.4f} to {v['ci95'][1]:+.4f})" for k, v in frozen["paired_vs_hard_head"].items()]

seeds = sorted(R.glob("finetune_seed[0-9].json"))
runs = [json.loads(p.read_text()) for p in seeds]
if runs:
    out += ["", "## 2. Fine-tuned MiniLM-L6 (22M parameters), end to end", "",
            "Loss = alpha x BCE(annotator vote share) + (1 - alpha) x BCE(hard label). 3 epochs max, lr 5e-5, batch 32, max 128 tokens, CPU.", ""]
    for run in runs:
        out += [f"### Seed {run['seed']}", "", head] + [row(r) for r in run["results"]]
        out += [""] + [f"- {k}: {v['diff']:+.4f} (95% CI {v['ci95'][0]:+.4f} to {v['ci95'][1]:+.4f})"
                       for k, v in run["paired_vs_finetuned_hard"].items()] + [""]
    if len(runs) > 1:
        out += [f"### Across {len(runs)} seeds (mean ± standard deviation, T = 1 rows)", "",
                "| Loss | Test macro-F1 | Soft CE | KL | ECE |", "|---|---|---|---|---|"]
        names = [r["name"] for r in runs[0]["results"] if ", T=" not in r["name"]]
        for n in names:
            rs = [next(r for r in run["results"] if r["name"] == n) for run in runs]

            def ms(k, rs=rs):
                v = [r[k] for r in rs]
                return f"{statistics.mean(v):.3f} ± {statistics.stdev(v):.3f}"

            out.append(f"| {n.replace('Fine-tuned MiniLM, ', '')} | {ms('test_macro_f1')} | {ms('test_soft_ce')} | "
                       f"{ms('test_soft_kl')} | {ms('test_ece')} |")
        diffs = {}
        for run in runs:
            for k, v in run["paired_vs_finetuned_hard"].items():
                diffs.setdefault(k, []).append(v["diff"])
        out += ["", "Paired difference vs the hard-label model, per seed:", ""]
        out += [f"- {k}: " + ", ".join(f"{d:+.4f}" for d in v) for k, v in diffs.items()]
Path("RESULTS.md").write_text("\n".join(out) + "\n")
print("\n".join(out))
