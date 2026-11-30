"""HTTP API for the classifier.

POST /v1/classify {"texts": ["...", "..."]}
-> for each text: label, p_sexist (calibrated to the annotator distribution),
   expected annotator votes out of 3, and a disagreement score
   (0 = annotators would agree, 1 = annotators would split 50/50).
"""
from __future__ import annotations

import os
import threading
import time

from fastapi import FastAPI
from pydantic import BaseModel, Field


class ClassifyRequest(BaseModel):
    texts: list[str] = Field(min_length=1, max_length=64)


class Prediction(BaseModel):
    text: str
    label: str
    p_sexist: float
    expected_sexist_votes_of_3: float
    disagreement: float


class ClassifyResponse(BaseModel):
    predictions: list[Prediction]
    model: dict
    latency_ms: float


def predict(predictor, texts: list[str]) -> list[Prediction]:
    raw, calibrated = predictor.label_proba(texts)
    out = []
    for t, r, p in zip(texts, raw, calibrated):
        p = float(p)
        out.append(Prediction(
            text=t[:200],
            label="sexist" if float(r) >= predictor.threshold else "not sexist",
            p_sexist=round(p, 4),
            expected_sexist_votes_of_3=round(3 * p, 2),
            disagreement=round(1 - abs(2 * p - 1), 4),
        ))
    return out


def default_predictor():
    kind = os.environ.get("SOFTLABEL_MODEL", "finetuned")
    if kind == "frozen":
        from .encoder import LlamaCppEncoder
        from .head import Head
        from .predictor import FrozenPredictor

        return FrozenPredictor(LlamaCppEncoder(), Head.load(os.environ.get("SOFTLABEL_HEAD", "artifacts/head.npz")))
    from .predictor import FineTunedPredictor

    return FineTunedPredictor(os.environ.get("SOFTLABEL_MODEL_DIR", "artifacts/minilm-softlabel"))


def create_app(predictor=None) -> FastAPI:
    app = FastAPI(title="softlabel-sexism", version="0.1.0")
    state = {"p": predictor}
    lock = threading.Lock()

    def get():
        if state["p"] is None:
            state["p"] = default_predictor()
        return state["p"]

    @app.get("/health")
    def health():
        return {"status": "ok"}

    @app.post("/v1/classify", response_model=ClassifyResponse)
    def classify(req: ClassifyRequest):
        t = time.perf_counter()
        with lock:
            p = get()
            preds = predict(p, req.texts)
        return ClassifyResponse(predictions=preds, model=p.info, latency_ms=round(1000 * (time.perf_counter() - t), 1))

    return app


def __getattr__(name: str):
    # `uvicorn softlabel.service:app` builds the app; the model loads on the first request
    if name == "app":
        return create_app()
    raise AttributeError(name)
