import joblib
from pathlib import Path

ROOT = Path(__file__).resolve().parent

models = {
    "SATELLITE": ROOT / "models" / "satellite_fire_model.joblib",
    "SENSOR": ROOT / "sensor_fire_detection" / "models" / "sensor_fire_model.joblib"
}

for name, path in models.items():

    print(f"\n========== {name} INPUT SCHEMA ==========")

    model = joblib.load(path)

    print("Expected features:")

    for index, feature in enumerate(model.feature_names_in_, start=1):
        print(f"{index}. {feature}")

    print("\nClasses:", model.classes_)