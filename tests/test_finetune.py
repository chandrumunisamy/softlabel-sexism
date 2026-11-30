"""Fine-tuning code on a tiny randomly initialised BERT (no download), so tests stay fast."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")


@pytest.fixture(scope="module")
def tiny_model_dir(tmp_path_factory):
    from transformers import BertConfig, BertModel, BertTokenizerFast

    d = tmp_path_factory.mktemp("tiny")
    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"] + ["women", "are", "bad", "good", "dogs", "cats", "nice", "the", "in", "kitchen"]
    (d / "vocab.txt").write_text("\n".join(vocab))
    BertTokenizerFast(vocab_file=str(d / "vocab.txt")).save_pretrained(d)
    torch.manual_seed(0)
    BertModel(BertConfig(vocab_size=len(vocab), hidden_size=16, num_hidden_layers=1, num_attention_heads=2,
                         intermediate_size=32)).save_pretrained(d)
    return str(d)


def test_mixed_targets():
    from softlabel.finetune import mixed_targets

    assert np.allclose(mixed_targets(np.array([1, 0]), np.array([2 / 3, 1 / 3]), 0.7), [0.7 * 2 / 3 + 0.3, 0.7 / 3])


def test_bce_is_linear_in_target():
    """Why one BCE on the mixed target equals alpha*BCE(soft) + (1-alpha)*BCE(hard)."""
    z = torch.tensor([0.3, -1.2, 2.0])
    soft, hard, a = torch.tensor([2 / 3, 1 / 3, 1.0]), torch.tensor([1.0, 0.0, 1.0]), 0.7
    bce = torch.nn.functional.binary_cross_entropy_with_logits
    assert torch.allclose(bce(z, a * soft + (1 - a) * hard), a * bce(z, soft) + (1 - a) * bce(z, hard))


def test_train_save_load_predict(tiny_model_dir, tmp_path):
    from softlabel.finetune import predict_logits, train
    from softlabel.predictor import FineTunedPredictor, save_finetuned, write_calibration

    texts = ["women are bad in the kitchen", "nice dogs", "women are bad", "good cats"] * 8
    hard = np.array([1, 0, 1, 0] * 8, dtype=float)
    soft = np.array([2 / 3, 0, 1, 1 / 3] * 8)
    seen = []
    model = train(tiny_model_dir, texts, hard, soft, alpha=0.7, epochs=3, lr=5e-3, batch=8,
                  on_epoch=lambda ep, m, t: seen.append(ep))
    assert seen == [1, 2, 3]
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(tiny_model_dir)
    z = predict_logits(model, tok, texts[:4])
    assert z[0] > z[1] and z[2] > z[3]  # learned the toy signal
    save_finetuned(model, tok, tmp_path / "m", meta={"alpha": 0.7})
    write_calibration(tmp_path / "m", threshold=0.4, temperature=2.0)
    p = FineTunedPredictor(tmp_path / "m")
    raw, cal = p.label_proba(texts[:4])
    assert np.allclose(raw, 1 / (1 + np.exp(-z)), atol=1e-5)
    assert np.allclose(cal, 1 / (1 + np.exp(-z / 2.0)), atol=1e-5)
    assert p.threshold == 0.4 and p.info["alpha"] == 0.7
