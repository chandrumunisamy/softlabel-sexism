import numpy as np
from fastapi.testclient import TestClient

from softlabel.encoder import HashingEncoder
from softlabel.head import train_head
from softlabel.predictor import FrozenPredictor
from softlabel.service import create_app


def make_predictor(temperature=1.0):
    enc = HashingEncoder()
    texts = ["women are inferior", "women belong in the kitchen", "nice weather today", "I like this song"] * 10
    y = np.array([1, 1, 0, 0] * 10, dtype=float)
    head = train_head(enc.encode(texts), y, y, alpha=1.0, c=10.0)
    head.temperature = temperature
    return FrozenPredictor(enc, head)


def test_classify_endpoint():
    c = TestClient(create_app(make_predictor()))
    assert c.get("/health").json()["status"] == "ok"
    r = c.post("/v1/classify", json={"texts": ["women belong in the kitchen", "nice weather today"]})
    assert r.status_code == 200
    a, b = r.json()["predictions"]
    assert a["label"] == "sexist" and b["label"] == "not sexist"
    assert a["p_sexist"] > 0.5 > b["p_sexist"]
    assert a["expected_sexist_votes_of_3"] == round(3 * a["p_sexist"], 2)
    assert 0 <= a["disagreement"] <= 1
    assert r.json()["model"]["threshold"] == 0.5


def test_temperature_changes_probability_not_label():
    texts = ["women belong in the kitchen", "nice weather today"]
    a = TestClient(create_app(make_predictor(1.0))).post("/v1/classify", json={"texts": texts}).json()["predictions"]
    b = TestClient(create_app(make_predictor(3.0))).post("/v1/classify", json={"texts": texts}).json()["predictions"]
    assert [x["label"] for x in a] == [x["label"] for x in b]
    assert abs(b[0]["p_sexist"] - 0.5) < abs(a[0]["p_sexist"] - 0.5)  # softer probability
    assert b[0]["disagreement"] > a[0]["disagreement"]


def test_input_limits():
    c = TestClient(create_app(make_predictor()))
    assert c.post("/v1/classify", json={"texts": []}).status_code == 422
    assert c.post("/v1/classify", json={"texts": ["x"] * 65}).status_code == 422
