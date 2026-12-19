
import pandas as pd
import joblib

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier

# Project paths
ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT / "dataset" / "processed" / "satellite_fire_detection_cleaned.csv"
MODEL_PATH = ROOT / "models" / "satellite_fire_model.joblib"

# Load dataset
df = pd.read_csv(DATA_PATH)

# Separate features and target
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

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Identify categorical and numerical columns
categorical_features = X.select_dtypes(
    include=["object", "category"]
).columns.tolist()

numerical_features = X.select_dtypes(
    include=["number"]
).columns.tolist()

# Preprocessing
preprocessor = ColumnTransformer(
    transformers=[
        ("categorical", OneHotEncoder(handle_unknown="ignore"),
         categorical_features),
        ("numerical", "passthrough", numerical_features)
    ]
)

# Random Forest classifier
model = RandomForestClassifier(
    n_estimators=200,
    random_state=42,
    class_weight="balanced",
    n_jobs=-1
)

# Complete ML pipeline
pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", model)
])

# Train model
print("\nTraining Random Forest model...")

pipeline.fit(X_train, y_train)

# Save trained pipeline
MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
joblib.dump(pipeline, MODEL_PATH)

print("\n========== MODEL TRAINING ==========")
print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))
print("Input features:", X.shape[1])
print("Algorithm: Random Forest")
print("Trees:", 200)
print("Model saved at:", MODEL_PATH)
print("\nModel training completed successfully!")
