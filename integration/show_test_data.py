
import pandas as pd
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# Load existing datasets
sat_df = pd.read_csv(
    ROOT / "dataset" / "processed" /
    "satellite_fire_detection_cleaned.csv"
)

sensor_df = pd.read_csv(
    ROOT / "sensor_fire_detection" / "dataset" /
    "processed" / "sensor_fire_cleaned.csv"
)

# Satellite model input features
sat_excluded = [
    "record_id",
    "observation_datetime_utc",
    "latitude",
    "longitude",
    "fire_radiative_power_mw",
    "label"
]

sat_features = sat_df.drop(columns=sat_excluded)

# Sensor model input features
sensor_features = [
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

# Convert actual records into JSON-safe dictionaries
sat_record = json.loads(
    sat_features.iloc[[0]].to_json(orient="records")
)[0]

sensor_record = json.loads(
    sensor_df[sensor_features].iloc[[0]].to_json(orient="records")
)[0]

payload = {
    "satellite": sat_record,
    "sensor": sensor_record
}

print("\n========== FIRELINE TEST INPUT ==========\n")
print(json.dumps(payload, indent=2))
