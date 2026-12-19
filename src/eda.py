
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# Project paths
ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT / "dataset" / "processed" / "satellite_fire_detection_cleaned.csv"
REPORT_PATH = ROOT / "reports"

REPORT_PATH.mkdir(exist_ok=True)

# Load data
df = pd.read_csv(DATA_PATH)

sns.set_theme(style="whitegrid")

# 1. Class distribution
plt.figure(figsize=(8, 5))
sns.countplot(data=df, x="label")
plt.title("Satellite Fire Detection - Class Distribution")
plt.xlabel("Class")
plt.ylabel("Number of Observations")
plt.tight_layout()
plt.savefig(REPORT_PATH / "class_distribution.png", dpi=300)
plt.close()

# 2. Brightness temperature by class
plt.figure(figsize=(9, 5))
sns.boxplot(
    data=df,
    x="label",
    y="brightness_temperature_k"
)
plt.title("Brightness Temperature by Fire Class")
plt.tight_layout()
plt.savefig(REPORT_PATH / "brightness_temperature.png", dpi=300)
plt.close()

# 3. FRP by class
plt.figure(figsize=(9, 5))
sns.boxplot(
    data=df,
    x="label",
    y="fire_radiative_power_mw"
)
plt.title("Fire Radiative Power by Class")
plt.tight_layout()
plt.savefig(REPORT_PATH / "frp_distribution.png", dpi=300)
plt.close()

# 4. Numerical feature correlation
numerical_df = df.select_dtypes(include="number")

plt.figure(figsize=(13, 9))
sns.heatmap(
    numerical_df.corr(),
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)
plt.title("Satellite Dataset - Correlation Heatmap")
plt.tight_layout()
plt.savefig(REPORT_PATH / "correlation_heatmap.png", dpi=300)
plt.close()

print("EDA completed successfully!")
print("All 4 graphs saved inside the reports folder.")
