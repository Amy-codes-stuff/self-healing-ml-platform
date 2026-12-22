import pytest
from fastapi.testclient import TestClient

from serving.app import create_app


class FakeModel:
    def __init__(self, broken=False):
        self.broken = broken
        self.seen = []

    def predict(self, text):
        if self.broken:
            raise RuntimeError("bad model")
        self.seen.append(text)
        return "lost_or_stolen_card", 0.98765


def test_predict_returns_intent_confidence_and_version():
    model = FakeModel()
    with TestClient(create_app(model, "v1")) as client:
        response = client.post("/predict", json={"text": "  I lost my card "})
        assert response.status_code == 200
        assert response.json() == {"intent": "lost_or_stolen_card", "confidence": 0.9877,
                                   "model_version": "v1"}
        assert model.seen[-1] == "I lost my card"
        assert client.get("/health").json() == {"status": "ok", "model_version": "v1"}


@pytest.mark.parametrize("body", [{}, {"text": ""}, {"text": "   "}, {"text": "x" * 1001}, {"text": 5}])
def test_bad_input_is_rejected(body):
    with TestClient(create_app(FakeModel(), "v1")) as client:
        assert client.post("/predict", json=body).status_code == 422


def test_broken_model_stops_startup():
    with pytest.raises(RuntimeError, match="bad model"):
        with TestClient(create_app(FakeModel(broken=True), "v1")):
            pass
