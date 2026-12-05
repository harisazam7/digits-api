from fastapi.testclient import TestClient
from sklearn.datasets import load_digits

from app.main import app

client = TestClient(app)


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok"}


def test_predict_known_digit():
    digits = load_digits()
    r = client.post("/predict", json={"pixels": digits.data[0].tolist()})
    assert r.status_code == 200
    body = r.json()
    assert body["digit"] == int(digits.target[0])
    assert abs(sum(body["probabilities"].values()) - 1.0) < 1e-3


def test_rejects_wrong_length():
    r = client.post("/predict", json={"pixels": [0.0] * 10})
    assert r.status_code == 422
