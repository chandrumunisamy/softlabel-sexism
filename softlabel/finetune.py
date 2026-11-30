"""Fine-tune a small transformer end to end with the soft-label objective.

Model: all-MiniLM-L6-v2 (22M parameters, 6 layers), mean pooling, one linear layer
that outputs a single logit (p = sigmoid(logit) is the share of annotators expected
to say "sexist").

Loss = alpha * BCE(p, annotator share) + (1 - alpha) * BCE(p, hard label)
BCE against the annotator share equals KL(annotators || model) plus a constant,
so this is the same KL + CE recipe as the EXIST 2026 paper, for a binary task.
"""
from __future__ import annotations

import time

import numpy as np
import torch
from torch import nn


class Classifier(nn.Module):
    def __init__(self, model_dir: str):
        super().__init__()
        from transformers import AutoModel

        self.encoder = AutoModel.from_pretrained(model_dir)
        self.dropout = nn.Dropout(0.1)
        self.head = nn.Linear(self.encoder.config.hidden_size, 1)

    def forward(self, input_ids, attention_mask):
        h = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        m = attention_mask.unsqueeze(-1).float()
        pooled = (h * m).sum(1) / m.sum(1).clamp(min=1e-9)  # mean pooling over real tokens
        return self.head(self.dropout(pooled)).squeeze(-1)


def mixed_targets(hard: np.ndarray, soft: np.ndarray, alpha: float) -> np.ndarray:
    # BCE is linear in the target, so alpha*BCE(soft) + (1-alpha)*BCE(hard) == BCE(mixed target)
    return alpha * soft + (1 - alpha) * hard


@torch.no_grad()
def predict_logits(model: Classifier, tok, texts: list[str], max_len: int = 128, batch: int = 128) -> np.ndarray:
    model.eval()
    out = []
    for i in range(0, len(texts), batch):
        enc = tok(texts[i : i + batch], truncation=True, max_length=max_len, padding=True, return_tensors="pt")
        out.append(model(enc["input_ids"], enc["attention_mask"]).numpy())
    return np.concatenate(out)


def train(model_dir: str, texts: list[str], hard: np.ndarray, soft: np.ndarray, alpha: float,
          epochs: int = 2, lr: float = 5e-5, batch: int = 32, max_len: int = 128, seed: int = 0,
          on_epoch=None) -> Classifier:
    from transformers import AutoTokenizer, get_linear_schedule_with_warmup

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    tok = AutoTokenizer.from_pretrained(model_dir)
    model = Classifier(model_dir)
    y = torch.tensor(mixed_targets(hard, soft, alpha), dtype=torch.float32)
    steps = epochs * ((len(texts) + batch - 1) // batch)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    sched = get_linear_schedule_with_warmup(opt, int(0.06 * steps), steps)
    loss_fn = nn.BCEWithLogitsLoss()
    for ep in range(epochs):
        model.train()
        order = rng.permutation(len(texts))
        t0, total = time.time(), 0.0
        for i in range(0, len(order), batch):
            idx = order[i : i + batch]
            enc = tok([texts[j] for j in idx], truncation=True, max_length=max_len, padding=True, return_tensors="pt")
            loss = loss_fn(model(enc["input_ids"], enc["attention_mask"]), y[idx])
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            total += loss.item() * len(idx)
        print(f"  alpha={alpha} epoch {ep + 1}/{epochs} loss {total / len(texts):.4f} ({time.time() - t0:.0f}s)", flush=True)
        if on_epoch:
            on_epoch(ep + 1, model, tok)
    return model
