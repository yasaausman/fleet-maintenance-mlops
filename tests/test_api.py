"""API tests: key required, input validated, personal data rejected, predictions returned."""
import importlib

import mlflow
import pytest
from fastapi.testclient import TestClient

from conftest import synthetic_features
from fleet import model
from fleet.registry import TRUSTED_TYPES

KEY = "test-key-not-a-secret"


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    path = tmp_path_factory.mktemp("m") / "model"
    mlflow.sklearn.save_model(model.fit("logreg", synthetic_features(1500)), path,
                              skops_trusted_types=TRUSTED_TYPES)
    mp = pytest.MonkeyPatch()
    mp.setenv("MODEL_URI", str(path))
    mp.setenv("API_KEY", KEY)
    import fleet.serve as serve
    serve = importlib.reload(serve)
    with TestClient(serve.app) as c:
        yield c
    mp.undo()


def good_row(**over):
    row = {"vehicle_id": "V001", "date": "2025-12-01", "km_today": 90.0, "max_engine_temp_c": 96.0,
           "active_fault_codes_7d": 1.0, "days_since_service": 120.0, "vehicle_type": "van",
           "make": "Ford", "depot": "East", "fuel_type": "diesel"}
    row.update(over)
    return row


def test_health_needs_no_key(client):
    assert client.get("/health").json()["status"] == "ok"


@pytest.mark.parametrize("headers", [{}, {"x-api-key": "wrong"}])
def test_key_required(client, headers):
    assert client.post("/predict", json=good_row(), headers=headers).status_code == 401


def test_valid_request(client):
    r = client.post("/predict", json=good_row(), headers={"x-api-key": KEY})
    assert r.status_code == 200
    assert 0 <= r.json()["probability"] <= 1


@pytest.mark.parametrize("bad", [{"km_today": -5}, {"max_engine_temp_c": 900},
                                 {"vehicle_id": "truck-1"}, {"driver_name": "Someone"}])
def test_bad_input_rejected(client, bad):
    assert client.post("/predict", json=good_row(**bad), headers={"x-api-key": KEY}).status_code == 422


def test_batch(client):
    r = client.post("/predict_batch", json={"rows": [good_row(), good_row(vehicle_id="V002")]},
                    headers={"x-api-key": KEY})
    assert r.status_code == 200 and len(r.json()) == 2


def test_refuses_to_start_without_key(monkeypatch):
    import fleet.serve as serve
    monkeypatch.delenv("API_KEY", raising=False)
    with pytest.raises(RuntimeError):
        serve.startup()
