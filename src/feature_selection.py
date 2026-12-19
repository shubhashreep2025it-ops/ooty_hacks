
import pandas as pd
from pathlib import Path

# Project paths
ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT / "dataset" / "processed" / "satellite_fire_detection_cleaned.csv"

# Load dataset
df = pd.read_csv(DATA_PATH)

# Target column
target = "label"

# Columns excluded from initial training
excluded_columns = [
    "record_id",
    "observation_datetime_utc",
    "latitude",
    "longitude",
    "fire_radiative_power_mw",
    "label"
]

# Select input features
X = df.drop(columns=excluded_columns)

# Select target
y = df[target]

print("\n========== FEATURE SELECTION ==========")

print("\nInput Features:")
for feature in X.columns:
    print("-", feature)

print("\nTotal Input Features:", X.shape[1])

print("\nTarget Distribution:")
print(y.value_counts())

print("\nInput Dataset Shape:", X.shape)
print("Target Dataset Shape:", y.shape)

print("\nFeature selection completed!")
