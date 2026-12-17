import joblib
import pytest
from fastapi.testclient import TestClient

from complaint_router.api.main import app
from complaint_router.train import build_model

TEXTS = {
    "mortgage": "my mortgage escrow payment on the house was wrong",
    "student_loan": "the student loan servicer ignored my college plan",
    "cards": "my credit card was charged an annual fee twice",
}


@pytest.fixture
def client(monkeypatch, tmp_path):
    model = build_model(alpha=0.01, min_df=1)
    model.fit([t for t in TEXTS.values() for _ in range(5)], [d for d in TEXTS for _ in range(5)])
    joblib.dump(model, tmp_path / "model.joblib")
    monkeypatch.setenv("MODEL_PATH", str(tmp_path / "model.joblib"))
    monkeypatch.setenv("MODEL_VERSION", "test")
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{(tmp_path / 'test.db').as_posix()}")
    with TestClient(app) as c:
        yield c


def predict(client, text):
    response = client.post("/predict", json={"text": text})
    assert response.status_code == 201
    return response.json()


def test_status_and_screen(client):
    assert client.get("/health").json() == {"status": "ok"}
    assert client.get("/ready").json() == {
        "status": "ready",
        "api_version": "dev",
        "model_version": "test",
    }
    assert "Complaint Router" in client.get("/").text


def test_clear_complaint_is_routed(client):
    result = predict(client, TEXTS["mortgage"])
    assert result["final_department"] == result["predicted_department"] == "mortgage"
    assert result["routed_automatically"]
    assert client.get("/complaints?waiting=true").json() == []


def test_unclear_complaint_is_corrected(client):
    result = predict(client, "something entirely unrelated happened")
    assert not result["routed_automatically"]
    assert result["final_department"] is None
    assert [c["id"] for c in client.get("/complaints?waiting=true").json()] == [result["id"]]

    other = next(d for d in TEXTS if d != result["predicted_department"])
    saved = client.post("/feedback", json={"complaint_id": result["id"], "department": other})
    assert saved.json()["final_department"] == other
    assert client.get("/stats").json() == {
        "received": 1,
        "routed_automatically": 0,
        "waiting_for_review": 0,
        "corrected": 1,
    }


def test_bad_input_is_rejected(client):
    assert client.post("/predict", json={"text": "   short   "}).status_code == 422
    unknown = {"complaint_id": "missing", "department": "cards"}
    assert client.post("/feedback", json=unknown).status_code == 404
    assert client.post("/feedback", json=unknown | {"department": "x"}).status_code == 422
