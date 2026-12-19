
import pandas as pd
from pathlib import Path

# Project root directory
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Dataset path
DATASET_PATH = (
    PROJECT_ROOT
    / "dataset"
    / "processed"
    / "satellite_fire_detection_cleaned.csv"
)

# Load dataset
df = pd.read_csv(DATASET_PATH)

print("\n========== SATELLITE DATASET INSPECTION ==========")

# 1. Dataset dimensions
print("\n1. Dataset Shape:")
print(df.shape)

# 2. Column names
print("\n2. Dataset Columns:")
print(df.columns.tolist())

# 3. Data types
print("\n3. Data Types:")
print(df.dtypes)

# 4. Missing values
print("\n4. Missing Values:")
print(df.isnull().sum())

# 5. Duplicate records
print("\n5. Duplicate Records:")
print(df.duplicated().sum())

# 6. Class distribution
print("\n6. Label Distribution:")
print(df["label"].value_counts())

# 7. Statistical summary
print("\n7. Numerical Feature Summary:")
print(df.describe())

# 8. FRP analysis
print("\n8. Fire Radiative Power by Label:")
print(
    df.groupby("label")["fire_radiative_power_mw"]
    .agg(["min", "max", "mean"])
)

print("\n========== INSPECTION COMPLETED ==========")
