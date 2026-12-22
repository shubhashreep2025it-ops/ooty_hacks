
from pathlib import Path
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT / "dataset" / "processed" / "satellite_fire_detection_cleaned.csv"
MODEL_PATH = ROOT / "models" / "satellite_fire_model.joblib"

# Load dataset and trained model
df = pd.read_csv(DATA_PATH)
model = joblib.load(MODEL_PATH)

# Prepare features and target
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

# Recreate the same test split used during training
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Predict
y_pred = model.predict(X_test)

# Calculate metrics
print("\n========== SATELLITE MODEL EVALUATION ==========")

print(f"\nAccuracy:  {accuracy_score(y_test, y_pred):.4f}")
print(f"Precision: {precision_score(y_test, y_pred, average='weighted', zero_division=0):.4f}")
print(f"Recall:    {recall_score(y_test, y_pred, average='weighted', zero_division=0):.4f}")
print(f"F1-score:  {f1_score(y_test, y_pred, average='weighted', zero_division=0):.4f}")

print("\nClassification Report:")
print(classification_report(y_test, y_pred, zero_division=0))

print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred, labels=model.classes_))

print("\nEvaluation completed successfully.")
