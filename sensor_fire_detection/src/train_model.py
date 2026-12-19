
import pandas as pd
import joblib

from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "dataset" / "processed" / "sensor_fire_cleaned.csv"
MODEL_PATH = BASE_DIR / "models" / "sensor_fire_model.joblib"

MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)

# Load dataset
df = pd.read_csv(DATA_PATH)

# Selected features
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

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Numerical preprocessing
numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

preprocessor = ColumnTransformer([
    ("numerical", numeric_pipeline, features)
])

# Random Forest model
classifier = RandomForestClassifier(
    n_estimators=200,
    random_state=42,
    class_weight="balanced",
    n_jobs=-1
)

# Complete pipeline
model = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", classifier)
])

# Train
print("Training sensor fire detection model...")

model.fit(X_train, y_train)

# Save model
joblib.dump(model, MODEL_PATH)

print("\n========== TRAINING COMPLETED ==========")
print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))
print("Features:", len(features))
print("Trees:", 200)
print("Model saved at:", MODEL_PATH)
