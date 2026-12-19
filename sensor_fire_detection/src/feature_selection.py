
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "dataset" / "processed" / "sensor_fire_cleaned.csv"

df = pd.read_csv(DATA_PATH)

# Target
target = "fire_label"

# Selected physical and environmental features
selected_features = [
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

# Verify that all requested features exist
missing_columns = [
    col for col in selected_features
    if col not in df.columns
]

if missing_columns:
    raise ValueError(f"Missing columns: {missing_columns}")

X = df[selected_features]
y = df[target]

print("\n========== REFINED FEATURE SELECTION ==========")

print("Total features:", X.shape[1])

print("\nSelected features:")
for i, col in enumerate(X.columns, start=1):
    print(i, col)

print("\nInput shape:", X.shape)
print("Target shape:", y.shape)

print("\nMissing values:")
print(X.isnull().sum()[X.isnull().sum() > 0])

print("\nTarget distribution:")
print(y.value_counts())
