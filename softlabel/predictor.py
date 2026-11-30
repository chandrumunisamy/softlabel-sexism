"""What the API serves: something that maps texts to p(sexist).

FineTunedPredictor: the fine-tuned MiniLM (the shipped model, best on dev).
FrozenPredictor: frozen multilingual encoder + logistic-regression head (the cheaper experiment).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Protocol

import numpy as np


class Predictor(Protocol):
    threshold: float
    info: dict

    def predict_proba(self, texts: list[str]) -> np.ndarray: ...


def save_finetuned(model, tok, out_dir: str | Path, meta: dict) -> None:
    import torch

    d = Path(out_dir)
    d.mkdir(parents=True, exist_ok=True)
    model.encoder.save_pretrained(d / "encoder")
    tok.save_pretrained(d / "encoder")
    torch.save(model.head.state_dict(), d / "head.pt")
    (d / "meta.json").write_text(json.dumps(meta, indent=2))


def write_calibration(out_dir: str | Path, **values) -> None:
    (Path(out_dir) / "calibration.json").write_text(json.dumps(values, indent=2))


class FineTunedPredictor:
    def __init__(self, model_dir: str | Path = "artifacts/minilm-softlabel", max_len: int = 128):
        import torch
        from transformers import AutoTokenizer

        from .finetune import Classifier

        d = Path(model_dir)
        self.tok = AutoTokenizer.from_pretrained(d / "encoder")
        self.model = Classifier(str(d / "encoder"))
        self.model.head.load_state_dict(torch.load(d / "head.pt"))
        self.model.eval()
        cal = json.loads((d / "calibration.json").read_text())
        self.threshold = float(cal["threshold"])
        self.temperature = float(cal["temperature"])
        self.max_len = max_len
        self.info = {"name": "MiniLM-L6 fine-tuned, 0.7 soft + 0.3 hard loss", **json.loads((d / "meta.json").read_text()),
                     "threshold": self.threshold, "temperature": self.temperature}

    def logits(self, texts: list[str]) -> np.ndarray:
        from .finetune import predict_logits

        return predict_logits(self.model, self.tok, texts, self.max_len)

    def predict_proba(self, texts: list[str]) -> np.ndarray:
        # The temperature only reshapes probabilities; the label uses the dev-tuned threshold on raw p
        return 1 / (1 + np.exp(-self.logits(texts) / self.temperature))

    def label_proba(self, texts: list[str]) -> tuple[np.ndarray, np.ndarray]:
        z = self.logits(texts)
        return 1 / (1 + np.exp(-z)), 1 / (1 + np.exp(-z / self.temperature))


class FrozenPredictor:
    def __init__(self, encoder, head):
        self.encoder, self.head = encoder, head
        self.threshold = head.threshold
        self.info = {**(head.meta or {}), "threshold": head.threshold, "temperature": head.temperature}

    def label_proba(self, texts: list[str]) -> tuple[np.ndarray, np.ndarray]:
        return self.head.label_proba(self.encoder.encode(texts))

    def predict_proba(self, texts: list[str]) -> np.ndarray:
        return self.label_proba(texts)[1]
