
from pathlib import Path

import joblib
import pandas as pd

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

ROOT = Path(__file__).resolve().parents[1]

SATELLITE_MODEL_PATH = (
    ROOT / "models" / "satellite_fire_model.joblib"
)

SENSOR_MODEL_PATH = (
    ROOT / "sensor_fire_detection"
    / "models" / "sensor_fire_model.joblib"
)

# Load both trained pipelines
satellite_model = joblib.load(SATELLITE_MODEL_PATH)
sensor_model = joblib.load(SENSOR_MODEL_PATH)

app = FastAPI(title="Fireline Unified Detection API")


class DetectionRequest(BaseModel):
    satellite: dict | None = None
    sensor: dict | None = None


def predict_model(model, data):
    features = list(model.feature_names_in_)
    missing = [f for f in features if f not in data]

    if missing:
        raise ValueError(f"Missing features: {missing}")

    X = pd.DataFrame(
        [[data[f] for f in features]],
        columns=features
    )

    prediction = model.predict(X)[0]
    probabilities = model.predict_proba(X)[0]

    confidence = float(max(probabilities))

    return {
        "prediction": str(prediction),
        "confidence": round(confidence, 4)
    }


def fuse_evidence(satellite, sensor):
    if satellite is None and sensor is None:
        return {
            "status": "insufficient_data",
            "message": "No detection evidence available"
        }

    if satellite is None:
        return {
            "status": "sensor_only",
            "message": "Assessment based on sensor evidence only"
        }

    if sensor is None:
        return {
            "status": "satellite_only",
            "message": "Assessment based on satellite evidence only"
        }

    sat_fire = satellite["prediction"] == "fire"
    sensor_fire = sensor["prediction"] == "1"

    if sat_fire and sensor_fire:
        status = "multi_source_fire_agreement"
    elif sat_fire or sensor_fire:
        status = "conflicting_evidence"
    elif satellite["prediction"] == "uncertain":
        status = "uncertain"
    else:
        status = "no_fire_indicated"

    return {
        "status": status,
        "satellite_detected_fire": sat_fire,
        "sensor_detected_fire": sensor_fire
    }


@app.get("/")
def home():
    return {"message": "Fireline Unified Detection API is running"}


@app.post("/detect")
def detect(request: DetectionRequest):

    satellite_result = None
    sensor_result = None

    try:
        if request.satellite is not None:
            satellite_result = predict_model(
                satellite_model,
                request.satellite
            )

        if request.sensor is not None:
            sensor_result = predict_model(
                sensor_model,
                request.sensor
            )

        fusion = fuse_evidence(
            satellite_result,
            sensor_result
        )

        return {
            "satellite": satellite_result,
            "sensor": sensor_result,
            "fusion": fusion
        }

    except Exception as error:
        raise HTTPException(
            status_code=422,
            detail=str(error)
        )
