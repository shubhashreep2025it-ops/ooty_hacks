
import pandas as pd
from pathlib import Path

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent

RAW_PATH = BASE_DIR / "dataset" / "raw" / "nasa_tamilnadu_hotspots.csv"
OUTPUT_PATH = BASE_DIR / "dataset" / "processed" / "nasa_tamilnadu_hotspots_cleaned.csv"


def preprocess_nasa_data():

    # Load NASA FIRMS data
    df = pd.read_csv(RAW_PATH)

    print("Original records:", len(df))

    # Remove duplicate observations
    df = df.drop_duplicates()

    # Remove records with missing coordinates
    df = df.dropna(subset=["latitude", "longitude"])

    # Convert numeric columns
    numeric_columns = [
        "latitude",
        "longitude",
        "bright_ti4",
        "bright_ti5",
        "scan",
        "track",
        "frp"
    ]

    for column in numeric_columns:
        df[column] = pd.to_numeric(df[column], errors="coerce")

    # Remove invalid coordinates
    df = df[
        df["latitude"].between(-90, 90) &
        df["longitude"].between(-180, 180)
    ]

    # Normalize confidence values
    df["confidence"] = df["confidence"].str.lower().str.strip()

    # Combine acquisition date and time
    df["acquisition_datetime"] = pd.to_datetime(
        df["acq_date"].astype(str) + " " +
        df["acq_time"].astype(str).str.zfill(4),
        format="%Y-%m-%d %H%M",
        errors="coerce"
    )

    # Save cleaned dataset
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT_PATH, index=False)

    print("Cleaned records:", len(df))
    print("Saved to:", OUTPUT_PATH)


if __name__ == "__main__":
    preprocess_nasa_data()
