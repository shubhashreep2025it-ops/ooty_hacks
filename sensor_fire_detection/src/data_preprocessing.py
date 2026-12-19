
import pandas as pd
from pathlib import Path

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent

RAW_PATH = BASE_DIR / "dataset" / "raw" / "sensor_training.csv"
PROCESSED_PATH = BASE_DIR / "dataset" / "processed" / "sensor_fire_cleaned.csv"

# Load dataset
df = pd.read_csv(RAW_PATH)

print("\n========== ORIGINAL DATASET ==========")
print("Shape:", df.shape)

# 1. Remove duplicate rows
df = df.drop_duplicates()

# 2. Remove identifiers and target leakage columns
drop_columns = [
    "record_id",
    "event_id",
    "sensor_id",
    "observation_status",
    "detection_evidence",
    "data_type"
]

df = df.drop(columns=drop_columns, errors="ignore")

# 3. Remove completely empty columns
empty_columns = df.columns[df.isna().all()].tolist()
df = df.drop(columns=empty_columns)

# 4. Remove constant columns
constant_columns = [
    col for col in df.columns
    if col != "fire_label" and df[col].nunique(dropna=False) <= 1
]

df = df.drop(columns=constant_columns)

# 5. Convert timestamp
if "timestamp_utc" in df.columns:
    df["timestamp_utc"] = pd.to_datetime(
        df["timestamp_utc"],
        errors="coerce",
        utc=True
    )

# 6. Validate target column
if "fire_label" not in df.columns:
    raise ValueError("Target column fire_label is missing!")

if df["fire_label"].isna().any():
    raise ValueError("Target column contains missing values!")

# Save cleaned dataset
PROCESSED_PATH.parent.mkdir(parents=True, exist_ok=True)
df.to_csv(PROCESSED_PATH, index=False)

print("\n========== PREPROCESSING RESULTS ==========")
print("Final shape:", df.shape)
print("Removed empty columns:", empty_columns)
print("Removed constant columns:", constant_columns)
print("Remaining missing values:", df.isnull().sum().sum())

print("\nTarget distribution:")
print(df["fire_label"].value_counts())

print("\nCleaned dataset saved at:")
print(PROCESSED_PATH)
