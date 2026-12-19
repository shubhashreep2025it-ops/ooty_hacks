
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "dataset" / "processed" / "sensor_fire_cleaned.csv"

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

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("========== DATA SPLITTING ==========")

print("Training features:", X_train.shape)
print("Testing features:", X_test.shape)

print("\nTraining target distribution:")
print(y_train.value_counts())

print("\nTesting target distribution:")
print(y_test.value_counts())
