# Results

All numbers below are produced by `scripts/train_eval.py`, `scripts/finetune_eval.py` and this script.
EDOS Task A (binary sexism), official splits: 14,000 train / 2,000 dev / 4,000 test posts, 3 annotators per post.
Thresholds, temperatures, regularisation and epochs are chosen on **dev only**. Test is used once per configuration.
Hard-label metrics use the raw score and dev-selected threshold at every temperature. Probability metrics use the probability after scaling.
In the historical result files, calibrated rows reuse the decision metrics from the paired T = 1 row under this rule.
Macro-F1 brackets are 95% bootstrap intervals over test posts.

## 1. Frozen encoder + logistic regression (and baselines)

Encoder: granite-embedding-multilingual 278M (XLM-RoBERTa architecture), GGUF F16 via llama.cpp, vectors not fine-tuned.

| System | Dev macro-F1 | Macro-F1 | Accuracy | F1 unanimous | F1 split votes | Soft CE ↓ | KL ↓ | ECE ↓ | Corr. with vote share |
|---|---|---|---|---|---|---|---|---|---|
| majority class (never sexist) | 0.431 | 0.431 [0.427, 0.435] | 0.757 | 0.445 | 0.375 | 0.573 | 0.433 | 0.000 | -0.000 |
| TF-IDF + LR (hard labels) | 0.767 | 0.768 [0.753, 0.783] | 0.827 | 0.820 | 0.616 | 0.425 | 0.284 | 0.019 | 0.655 |
| Encoder + LR, hard labels (CE) | 0.712 | 0.710 [0.694, 0.726] | 0.791 | 0.764 | 0.552 | 0.459 | 0.319 | 0.010 | 0.551 |
| Encoder + LR, hard labels (CE), T=1.15 | 0.712 | 0.710 [0.694, 0.726] | 0.791 | 0.764 | 0.552 | 0.457 | 0.316 | 0.022 | 0.552 |
| Encoder + LR, mixed 0.7 soft + 0.3 hard | 0.719 | 0.716 [0.700, 0.732] | 0.790 | 0.770 | 0.556 | 0.453 | 0.312 | 0.011 | 0.561 |
| Encoder + LR, mixed 0.7 soft + 0.3 hard, T=1.05 | 0.719 | 0.716 [0.700, 0.732] | 0.790 | 0.770 | 0.556 | 0.453 | 0.312 | 0.018 | 0.561 |
| Encoder + LR, soft labels (KL) | 0.715 | 0.710 [0.694, 0.726] | 0.782 | 0.761 | 0.557 | 0.453 | 0.313 | 0.019 | 0.559 |
| Encoder + LR, soft labels (KL), T=1.0 | 0.715 | 0.710 [0.694, 0.726] | 0.782 | 0.761 | 0.557 | 0.453 | 0.313 | 0.019 | 0.559 |

Paired difference in test macro-F1 against the frozen hard-label head:

- majority minus hard-label head: -0.2787 (95% CI -0.2958 to -0.2619)
- tfidf minus hard-label head: +0.0584 (95% CI +0.0410 to +0.0754)
- Encoder + LR, mixed 0.7 soft + 0.3 hard minus hard-label head: +0.0064 (95% CI -0.0017 to +0.0146)
- Encoder + LR, soft labels (KL) minus hard-label head: +0.0006 (95% CI -0.0088 to +0.0100)

## 2. Fine-tuned MiniLM-L6 (22M parameters), end to end

Loss = alpha x BCE(annotator vote share) + (1 - alpha) x BCE(hard label). 3 epochs max, lr 5e-5, batch 32, max 128 tokens, CPU.

### Seed 0

| System | Dev macro-F1 | Macro-F1 | Accuracy | F1 unanimous | F1 split votes | Soft CE ↓ | KL ↓ | ECE ↓ | Corr. with vote share |
|---|---|---|---|---|---|---|---|---|---|
| Fine-tuned MiniLM, hard labels (CE) | 0.800 | 0.797 [0.782, 0.811] | 0.847 | 0.856 | 0.630 | 0.399 | 0.258 | 0.055 | 0.717 |
| Fine-tuned MiniLM, hard labels (CE), T=1.2 | 0.800 | 0.797 [0.782, 0.811] | 0.847 | 0.856 | 0.630 | 0.391 | 0.250 | 0.070 | 0.720 |
| Fine-tuned MiniLM, mixed 0.7 soft + 0.3 hard | 0.803 | 0.814 [0.799, 0.828] | 0.868 | 0.880 | 0.640 | 0.383 | 0.242 | 0.037 | 0.737 |
| Fine-tuned MiniLM, mixed 0.7 soft + 0.3 hard, T=1.35 | 0.803 | 0.814 [0.799, 0.828] | 0.868 | 0.880 | 0.640 | 0.365 | 0.224 | 0.050 | 0.743 |
| Fine-tuned MiniLM, soft labels (KL) | 0.798 | 0.810 [0.795, 0.823] | 0.866 | 0.879 | 0.626 | 0.376 | 0.235 | 0.035 | 0.738 |
| Fine-tuned MiniLM, soft labels (KL), T=1.3 | 0.798 | 0.810 [0.795, 0.823] | 0.866 | 0.879 | 0.626 | 0.364 | 0.223 | 0.048 | 0.742 |

- Fine-tuned MiniLM, mixed 0.7 soft + 0.3 hard minus fine-tuned hard: +0.0174 (95% CI +0.0064 to +0.0281)
- Fine-tuned MiniLM, soft labels (KL) minus fine-tuned hard: +0.0129 (95% CI +0.0018 to +0.0239)

### Seed 1

| System | Dev macro-F1 | Macro-F1 | Accuracy | F1 unanimous | F1 split votes | Soft CE ↓ | KL ↓ | ECE ↓ | Corr. with vote share |
|---|---|---|---|---|---|---|---|---|---|
| Fine-tuned MiniLM, hard labels (CE) | 0.804 | 0.818 [0.803, 0.831] | 0.867 | 0.872 | 0.668 | 0.457 | 0.316 | 0.065 | 0.715 |
| Fine-tuned MiniLM, hard labels (CE), T=1.8 | 0.804 | 0.818 [0.803, 0.831] | 0.867 | 0.872 | 0.668 | 0.378 | 0.237 | 0.049 | 0.730 |
| Fine-tuned MiniLM, mixed 0.7 soft + 0.3 hard | 0.806 | 0.822 [0.807, 0.835] | 0.873 | 0.882 | 0.659 | 0.381 | 0.240 | 0.037 | 0.741 |
| Fine-tuned MiniLM, mixed 0.7 soft + 0.3 hard, T=1.35 | 0.806 | 0.822 [0.807, 0.835] | 0.873 | 0.882 | 0.659 | 0.361 | 0.221 | 0.042 | 0.747 |
| Fine-tuned MiniLM, soft labels (KL) | 0.805 | 0.818 [0.804, 0.832] | 0.871 | 0.882 | 0.648 | 0.367 | 0.226 | 0.018 | 0.744 |
| Fine-tuned MiniLM, soft labels (KL), T=1.2 | 0.805 | 0.818 [0.804, 0.832] | 0.871 | 0.882 | 0.648 | 0.360 | 0.219 | 0.036 | 0.746 |

- Fine-tuned MiniLM, mixed 0.7 soft + 0.3 hard minus fine-tuned hard: +0.0038 (95% CI -0.0031 to +0.0107)
- Fine-tuned MiniLM, soft labels (KL) minus fine-tuned hard: +0.0006 (95% CI -0.0082 to +0.0092)

### Seed 2

| System | Dev macro-F1 | Macro-F1 | Accuracy | F1 unanimous | F1 split votes | Soft CE ↓ | KL ↓ | ECE ↓ | Corr. with vote share |
|---|---|---|---|---|---|---|---|---|---|
| Fine-tuned MiniLM, hard labels (CE) | 0.804 | 0.810 [0.796, 0.824] | 0.861 | 0.871 | 0.643 | 0.456 | 0.315 | 0.067 | 0.714 |
| Fine-tuned MiniLM, hard labels (CE), T=1.75 | 0.804 | 0.810 [0.796, 0.824] | 0.861 | 0.871 | 0.643 | 0.378 | 0.237 | 0.048 | 0.730 |
| Fine-tuned MiniLM, mixed 0.7 soft + 0.3 hard | 0.810 | 0.806 [0.792, 0.820] | 0.849 | 0.862 | 0.643 | 0.376 | 0.235 | 0.025 | 0.742 |
| Fine-tuned MiniLM, mixed 0.7 soft + 0.3 hard, T=1.3 | 0.810 | 0.806 [0.792, 0.820] | 0.849 | 0.862 | 0.643 | 0.361 | 0.220 | 0.028 | 0.746 |
| Fine-tuned MiniLM, soft labels (KL) | 0.809 | 0.811 [0.795, 0.824] | 0.858 | 0.873 | 0.636 | 0.370 | 0.230 | 0.017 | 0.742 |
| Fine-tuned MiniLM, soft labels (KL), T=1.2 | 0.809 | 0.811 [0.795, 0.824] | 0.858 | 0.873 | 0.636 | 0.361 | 0.221 | 0.018 | 0.745 |

- Fine-tuned MiniLM, mixed 0.7 soft + 0.3 hard minus fine-tuned hard: -0.0039 (95% CI -0.0136 to +0.0062)
- Fine-tuned MiniLM, soft labels (KL) minus fine-tuned hard: +0.0001 (95% CI -0.0094 to +0.0095)

### Across 3 seeds (mean ± standard deviation, T = 1 rows)

| Loss | Test macro-F1 | Soft CE | KL | ECE |
|---|---|---|---|---|
| hard labels (CE) | 0.808 ± 0.011 | 0.437 ± 0.033 | 0.297 ± 0.033 | 0.063 ± 0.006 |
| mixed 0.7 soft + 0.3 hard | 0.814 ± 0.008 | 0.380 ± 0.004 | 0.239 ± 0.004 | 0.033 ± 0.007 |
| soft labels (KL) | 0.813 ± 0.005 | 0.371 ± 0.004 | 0.230 ± 0.004 | 0.024 ± 0.010 |

Paired difference vs the hard-label model, per seed:

- Fine-tuned MiniLM, mixed 0.7 soft + 0.3 hard minus fine-tuned hard: +0.0174, +0.0038, -0.0039
- Fine-tuned MiniLM, soft labels (KL) minus fine-tuned hard: +0.0129, +0.0006, +0.0001
