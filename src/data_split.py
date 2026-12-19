
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT / "dataset" / "processed" / "satellite_fire_detection_cleaned.csv"

df = pd.read_csv(DATA_PATH)

excluded_columns = [
    "record_id",
    "observation_datetime_utc",
    "latitude",
    "longitude",
    "fire_radiative_power_mw",
    "label"
]

X = df.drop(columns=excluded_columns)
y = df["label"]

# Split dataset into training and testing
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\n========== DATA SPLITTING ==========")

print("Training features:", X_train.shape)
print("Testing features:", X_test.shape)

print("\nTraining class distribution:")
print(y_train.value_counts())

print("\nTesting class distribution:")
print(y_test.value_counts())

print("\nData splitting completed!")
