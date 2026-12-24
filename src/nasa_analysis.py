
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "dataset" / "processed" / "nasa_tamilnadu_hotspots_cleaned.csv"


def analyze_nasa_data():

    df = pd.read_csv(DATA_PATH)

    print("\n========== NASA FIRMS HOTSPOT ANALYSIS ==========")

    print("\n1. Total observations:", len(df))

    print("\n2. Confidence distribution:")
    print(df["confidence"].value_counts().to_string())

    print("\n3. Day/Night distribution:")
    print(df["daynight"].value_counts().to_string())

    print("\n4. Average thermal brightness:")
    print("TI4:", round(df["bright_ti4"].mean(), 2), "K")
    print("TI5:", round(df["bright_ti5"].mean(), 2), "K")

    print("\n5. Average Fire Radiative Power:")
    print(round(df["frp"].mean(), 2), "MW")

    print("\n6. Geographic coverage:")
    print("Latitude:", df["latitude"].min(), "to", df["latitude"].max())
    print("Longitude:", df["longitude"].min(), "to", df["longitude"].max())

    print("\n7. Daily observations:")
    print(df.groupby("acq_date").size().to_string())

    print("\n8. Highest FRP observations:")
    print(
        df.nlargest(5, "frp")[
            ["latitude", "longitude", "bright_ti4", "frp", "confidence", "acq_date"]
        ].to_string(index=False)
    )

    print("\n=================================================")


if __name__ == "__main__":
    analyze_nasa_data()
