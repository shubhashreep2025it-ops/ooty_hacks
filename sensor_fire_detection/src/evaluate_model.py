
import pandas as pd
import joblib

import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "dataset" / "processed" / "sensor_fire_cleaned.csv"
MODEL_PATH = BASE_DIR / "models" / "sensor_fire_model.joblib"
REPORT_DIR = BASE_DIR / "reports"

REPORT_DIR.mkdir(parents=True, exist_ok=True)

# Load dataset and model
df = pd.read_csv(DATA_PATH)
model = joblib.load(MODEL_PATH)

# Features
features = [
    "ambient_temperature_c",
    "ground_temperature_c",
    "temperature_change_rate_c_per_hour",
    "relative_humidity_percent",
    "humidity_change_rate_percent_per_hour",
    "dew_point_c",
    "wind_speed_kmh",
    "wind_direction_degrees",
    "wind_gust_speed_kmh",
    "rainfall_mm",
    "rainfall_last_24h_mm",
    "atmospheric_pressure_hpa",
    "solar_radiation_w_m2",
    "smoke_concentration_ppm",
    "pm25_ug_m3",
    "pm10_ug_m3",
    "carbon_monoxide_ppm",
    "carbon_dioxide_ppm",
    "vegetation_density_percent",
    "ndvi",
    "vegetation_moisture_percent",
    "soil_moisture_percent",
    "fuel_moisture_percent",
    "vegetation_dryness_index",
    "forest_density_percent"
]

X = df[features]
y = df["fire_label"]

# Recreate the same test split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Predict
y_pred = model.predict(X_test)

# Metrics
print("\n========== MODEL EVALUATION ==========")

print("Accuracy:", round(accuracy_score(y_test, y_pred), 4))
print("Precision:", round(precision_score(y_test, y_pred, zero_division=0), 4))
print("Recall:", round(recall_score(y_test, y_pred, zero_division=0), 4))
print("F1 Score:", round(f1_score(y_test, y_pred, zero_division=0), 4))

print("\nClassification Report:")
print(classification_report(
    y_test,
    y_pred,
    target_names=["No Fire", "Fire"],
    zero_division=0
))

# Confusion matrix
cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(7, 5))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["No Fire", "Fire"],
    yticklabels=["No Fire", "Fire"]
)

plt.title("Sensor Fire Detection - Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.tight_layout()

plt.savefig(
    REPORT_DIR / "sensor_confusion_matrix.png",
    dpi=300
)

plt.close()

print("\nConfusion matrix saved successfully.")
