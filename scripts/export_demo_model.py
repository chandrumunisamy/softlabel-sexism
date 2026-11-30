"""Export the shipped MiniLM checkpoint and verify INT8 scores on EDOS."""

import json
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from softlabel.data import download, load
from softlabel.metrics import macro_f1, soft_cross_entropy, soft_kl
from softlabel.predictor import FineTunedPredictor


def export(model, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(".cache")
    staging.mkdir(exist_ok=True)
    fp32 = staging / "minilm-fp32.onnx"

    example = model.tok(["An example sentence."], return_tensors="pt")
    torch.onnx.export(
        model.model, (example["input_ids"], example["attention_mask"]), str(fp32),
        dynamo=False, opset_version=17, input_names=["input_ids", "attention_mask"],
        output_names=["logits"], dynamic_axes={"input_ids": {0: "batch", 1: "tokens"},
                                               "attention_mask": {0: "batch", 1: "tokens"},
                                               "logits": {0: "batch"}},
    )
    quantize_dynamic(str(fp32), str(target), weight_type=QuantType.QInt8,
                     op_types_to_quantize=["MatMul", "Gather"])


def check(model, target):
    download()
    test = load()["test"]
    labels, votes = np.array(test.hard), np.array(test.soft)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    session = ort.InferenceSession(str(target), options, providers=["CPUExecutionProvider"])
    full, quantized = [], []
    for start in range(0, len(labels), 32):
        batch = test.texts[start:start + 32]
        full.extend(model.logits(batch))
        encoded = model.tok(batch, padding=True, truncation=True, max_length=model.max_len, return_tensors="np")
        inputs = {key: encoded[key] for key in ("input_ids", "attention_mask")}
        quantized.extend(session.run(["logits"], inputs)[0])

    def score(logits):
        z = np.array(logits)
        raw = 1 / (1 + np.exp(-z))
        calibrated = 1 / (1 + np.exp(-z / model.temperature))
        return {
            "macro_f1": macro_f1(labels, raw >= model.threshold),
            "soft_ce": soft_cross_entropy(calibrated, votes),
            "kl": soft_kl(calibrated, votes),
        }

    return {"test_posts": len(labels), "checkpoint": score(full), "int8_onnx": score(quantized)}


if __name__ == "__main__":
    torch.set_num_threads(4)
    predictor = FineTunedPredictor()
    target = Path("demo/minilm-int8.onnx")
    export(predictor, target)
    scores = check(predictor, target)
    Path("results/deployment_check.json").write_text(json.dumps(scores, indent=2) + "\n")
