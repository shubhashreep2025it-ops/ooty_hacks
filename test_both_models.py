import joblib
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parent

models = {
    "SATELLITE": {
        "model": ROOT / "models" / "satellite_fire_model.joblib",
        "data": ROOT / "dataset" / "processed" / "satellite_fire_detection_cleaned.csv",
        "target": "label"
    },
    "SENSOR": {
        "model": ROOT / "sensor_fire_detection" / "models" / "sensor_fire_model.joblib",
        "data": ROOT / "sensor_fire_detection" / "dataset" / "processed" / "sensor_fire_cleaned.csv",
        "target": "fire_label"
    }
}

for name, config in models.items():

    print(f"\n========== {name} MODEL TEST ==========")

    try:
        # Load trained pipeline
        model = joblib.load(config["model"])
        print("Model loaded successfully")

        # Load processed dataset
        df = pd.read_csv(config["data"])

        # Get exact training feature names
        features = list(model.feature_names_in_)

        # Prepare sample using the original feature order
        X = df[features].head(5)

        # Generate predictions
        predictions = model.predict(X)
        probabilities = model.predict_proba(X)

        print("Input features:", len(features))
        print("Model classes:", model.classes_)
        print("Predictions:", predictions)
        print("Probabilities:")
        print(probabilities)

        print(f"{name} MODEL TEST PASSED")

    except Exception as e:
        print(f"{name} MODEL TEST FAILED")
        print("Error:", str(e))