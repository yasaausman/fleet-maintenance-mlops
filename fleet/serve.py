"""Serving API (started from the Week 9 lab pattern, schema changed for the fleet data).

  export API_KEY=...            # required; the app refuses to start without it
  uvicorn fleet.serve:app --port 8000

The model is the registered champion (models:/fleet-unplanned-repair-14d@champion): the same
fitted pipeline object (preprocessing + classifier) the training code produced, so there is no
train/serve skew. MODEL_URI can point elsewhere (tests use a local model folder).
"""
import os
import secrets
import time
from typing import Optional

import mlflow
import pandas as pd
from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel, ConfigDict, Field, create_model

from fleet.clean import BOUNDS
from fleet.config import MLFLOW_URI, MODEL_NAME
from fleet.features import CATEGORICAL_FEATURES, DAILY, FEATURES, ROLL

# Allowed range per numeric feature. Missing (null) is allowed: the pipeline imputes it, as in training.
RANGES = {c: BOUNDS[c] for c in DAILY}
RANGES.update({f"{c}_7d": BOUNDS[c] for c in ROLL})
RANGES.update({"days_since_service": (0, 3_650), "km_since_service": (0, 500_000),
               "vehicle_age_years": (0, 50), "days_since_unplanned": (0, 3_650),
               "unplanned_prior_90d": (0, 90)})


_fields = {"vehicle_id": (str, Field(pattern=r"^V\d{3}$")),
           "date": (Optional[str], Field(default=None, pattern=r"^\d{4}-\d{2}-\d{2}$"))}
_fields.update({c: (Optional[float], Field(default=None, ge=lo, le=hi)) for c, (lo, hi) in RANGES.items()})
# Categories are free text (max 30 chars): an unseen value is ignored by the one-hot encoder,
# exactly as in training, rather than rejected.
_fields.update({c: (Optional[str], Field(default=None, max_length=30)) for c in CATEGORICAL_FEATURES})
# extra="forbid": any field not in the schema is rejected, e.g. driver_name (personal data).
VehicleDay = create_model("VehicleDay", __config__=ConfigDict(extra="forbid"), **_fields)


class Batch(BaseModel):
    model_config = ConfigDict(extra="forbid")
    rows: list[VehicleDay] = Field(min_length=1, max_length=5_000)


class Prediction(BaseModel):
    vehicle_id: str
    date: Optional[str]
    probability: float


app = FastAPI(title="Fleet unplanned-repair risk (14 days)")
STATE: dict = {}


def load_model():
    if "model" not in STATE:
        mlflow.set_tracking_uri(MLFLOW_URI)
        uri = os.environ.get("MODEL_URI", f"models:/{MODEL_NAME}@champion")
        STATE["model"] = mlflow.sklearn.load_model(uri)
        STATE["model_uri"] = uri
    return STATE["model"]


@app.on_event("startup")
def startup():
    if not os.environ.get("API_KEY"):
        raise RuntimeError("API_KEY is not set; refusing to start without authentication")
    load_model()


def check_key(x_api_key: Optional[str]):
    expected = os.environ.get("API_KEY")
    if not expected or not x_api_key or not secrets.compare_digest(x_api_key, expected):
        raise HTTPException(status_code=401, detail="missing or wrong API key")


def _score(rows: list) -> list[Prediction]:
    df = pd.DataFrame([r.model_dump() for r in rows])
    for c in CATEGORICAL_FEATURES:  # same normalisation as cleaning
        df[c] = df[c].str.strip().str.lower()
    p = load_model().predict_proba(df[FEATURES])[:, 1]
    return [Prediction(vehicle_id=r.vehicle_id, date=r.date, probability=round(float(x), 4))
            for r, x in zip(rows, p)]


@app.get("/health")
def health():
    return {"status": "ok", "model_uri": STATE.get("model_uri")}


@app.post("/predict", response_model=Prediction)
def predict(item: VehicleDay, x_api_key: Optional[str] = Header(default=None)):
    check_key(x_api_key)
    return _score([item])[0]


@app.post("/predict_batch", response_model=list[Prediction])
def predict_batch(batch: Batch, x_api_key: Optional[str] = Header(default=None)):
    check_key(x_api_key)
    t = time.perf_counter()
    out = _score(batch.rows)
    app.state.last_batch_ms = (time.perf_counter() - t) * 1000
    return out
