
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "dataset" / "processed" / "sensor_fire_cleaned.csv"
REPORT_DIR = BASE_DIR / "reports"

REPORT_DIR.mkdir(parents=True, exist_ok=True)

# Load cleaned dataset
df = pd.read_csv(DATA_PATH)

sns.set_theme(style="whitegrid")

# Convert labels for better graph readability
df["fire_status"] = df["fire_label"].map({
    0: "No Fire",
    1: "Fire"
})

# 1. Class Distribution
plt.figure(figsize=(7, 5))
sns.countplot(data=df, x="fire_status")
plt.title("Fire vs No Fire Distribution")
plt.xlabel("Fire Status")
plt.ylabel("Number of Records")
plt.savefig(REPORT_DIR / "class_distribution.png", dpi=300)
plt.close()

# 2. Temperature Distribution
plt.figure(figsize=(8, 5))
sns.boxplot(data=df, x="fire_status", y="ambient_temperature_c")
plt.title("Ambient Temperature vs Fire Status")
plt.savefig(REPORT_DIR / "temperature_distribution.png", dpi=300)
plt.close()

# 3. Humidity Distribution
plt.figure(figsize=(8, 5))
sns.boxplot(data=df, x="fire_status", y="relative_humidity_percent")
plt.title("Humidity vs Fire Status")
plt.savefig(REPORT_DIR / "humidity_distribution.png", dpi=300)
plt.close()

# 4. Smoke Concentration Distribution
plt.figure(figsize=(8, 5))
sns.boxplot(data=df, x="fire_status", y="smoke_concentration_ppm")
plt.title("Smoke Concentration vs Fire Status")
plt.savefig(REPORT_DIR / "smoke_distribution.png", dpi=300)
plt.close()

# 5. Correlation Heatmap
numeric_columns = [
    "ambient_temperature_c",
    "ground_temperature_c",
    "relative_humidity_percent",
    "wind_speed_kmh",
    "smoke_concentration_ppm",
    "pm25_ug_m3",
    "pm10_ug_m3",
    "carbon_monoxide_ppm",
    "carbon_dioxide_ppm",
    "vegetation_moisture_percent",
    "fuel_moisture_percent",
    "fire_label"
]

plt.figure(figsize=(13, 9))

correlation = df[numeric_columns].corr()

sns.heatmap(
    correlation,
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)

plt.title("Sensor Features Correlation Heatmap")
plt.tight_layout()
plt.savefig(REPORT_DIR / "correlation_heatmap.png", dpi=300)
plt.close()

print("========== EDA COMPLETED ==========")
print("Dataset shape:", df.shape)
print("Graphs generated:", 5)
print("Saved in:", REPORT_DIR)
