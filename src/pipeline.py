"""Cleaning and feature engineering shared by training and prediction (FIRELINE v3)."""
import numpy as np
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
F = ROOT / "dataset" / "original_expanded_32000.xlsx"
META = [
    "record_id", "date", "split", "is_synthetic", "data_origin",
    "source_record_id", "year", "month", "day_of_year", "pdate", "season"
]
RANGES = {
    "relative_humidity_pct": (0, 100),
    "ndvi": (-1, 1),
    "evi": (-1, 1),
    "fuel_moisture_live_pct": (0, 100),
    "fuel_moisture_dead_pct": (0, 100),
    "soil_moisture_pct": (0, 100),
    "vegetation_dryness_index": (0, 100),
    "tmax_c": (-10, 50),
    "tmin_c": (-20, 40),
    "wind_direction_deg": (0, 360),
}
CAT = ["state", "vegetation_type", "terrain_type", "soil_type"]


def get_season(month: int) -> str:
    """Map calendar month (1-12) to Indian meteorological season."""
    if month in (12, 1, 2):
        return "Winter (DJF)"
    if month in (3, 4, 5):
        return "Pre-Monsoon/Summer (MAM)"
    if month in (6, 7, 8, 9):
        return "Monsoon (JJAS)"
    return "Post-Monsoon (ON)"


def load() -> pd.DataFrame:
    d = pd.read_excel(F, sheet_name="features")
    d["date"] = pd.to_datetime(d["date"])
    return d


def violations(d: pd.DataFrame) -> dict:
    return {
        "range": sum(((d[c] < a) | (d[c] > b)).sum() for c, (a, b) in RANGES.items()),
        "tmin>tmax": (d.tmin_c > d.tmax_c).sum(),
        "speed>max": (d.wind_speed_m_s > d.wind_max_m_s + 1e-9).sum(),
        "max>gust": (d.wind_max_m_s > d.wind_gust_m_s + 1e-9).sum(),
        "7>30": (d.rainfall_prev_7d_mm > d.rainfall_prev_30d_mm + 1e-9).sum(),
        "dew>tavg": (d.dew_point_c > d.tavg_c + 0.01).sum(),
        "tavg!=mean": ((d.tavg_c - (d.tmax_c + d.tmin_c) / 2).abs() > 0.01).sum(),
        "ts!=lightning": ((d.thunderstorm == "Yes") != (d.lightning_count_prev_24h > 0)).sum(),
        "doy": (d.day_of_year != d.date.dt.dayofyear).sum(),
        "month": (d.month != d.date.dt.month).sum(),
        "dead>live": (d.fuel_moisture_dead_pct > d.fuel_moisture_live_pct).sum(),
    }


def clean(d: pd.DataFrame) -> pd.DataFrame:
    d = d.copy()
    for c, (a, b) in RANGES.items():
        d[c] = d[c].clip(a, b)
    d["tavg_c"] = (d.tmax_c + d.tmin_c) / 2
    d["rainfall_prev_30d_mm"] = np.maximum(d.rainfall_prev_30d_mm, d.rainfall_prev_7d_mm)
    d["thunderstorm"] = np.where(d.lightning_count_prev_24h > 0, "Yes", "No")
    d["fuel_moisture_dead_pct"] = np.minimum(d.fuel_moisture_dead_pct, d.fuel_moisture_live_pct)
    d.loc[d.elevation_m == 0, "elevation_m"] = np.nan
    return d


def feats(d: pd.DataFrame, eng: bool = True, coords: bool = False, drop_state: bool = False) -> pd.DataFrame:
    drop_cols = META + ["fire_next_24h"] + ([] if coords else ["latitude", "longitude"])
    X = d.drop(columns=drop_cols, errors="ignore").copy()
    X["thunderstorm"] = (X.thunderstorm == "Yes").astype(int)
    X["tourism_activity"] = X.tourism_activity.map({"Low": 0, "Medium": 1, "High": 2})
    a = 2 * np.pi * d.date.dt.dayofyear / 365.25
    X["season_sin"], X["season_cos"] = np.sin(a), np.cos(a)
    if eng:
        es = lambda t: 0.6108 * np.exp(17.27 * t / (t + 237.3))
        X["vpd_kpa"] = es(d.tavg_c) * (1 - d.relative_humidity_pct / 100)
        X["dew_depression"] = d.tavg_c - d.dew_point_c
        X["hot_dry"] = d.tmax_c * (100 - d.relative_humidity_pct) / 100
        X["wind_dry"] = d.wind_speed_m_s * X.vpd_kpa
        X["fuel_dryness"] = 100 - d.fuel_moisture_live_pct
        X["dead_fuel_dry_wind"] = (100 - d.fuel_moisture_dead_pct) * d.wind_max_m_s
        X["rain_recent_share"] = d.rainfall_prev_7d_mm / (d.rainfall_prev_30d_mm + 1)
        X["dry_spell"] = 1 / (1 + d.rainfall_prev_30d_mm)
        X["drought_vpd"] = d.drought_index * X.vpd_kpa
        X["lightning_dry"] = d.lightning_count_prev_24h * (100 - d.fuel_moisture_dead_pct)
        X["temp_range"] = d.tmax_c - d.tmin_c
        X["ndvi_evi_gap"] = d.ndvi - d.evi
    cat_cols = [c for c in CAT if not (drop_state and c == "state") and c in X.columns]
    if drop_state and "state" in X.columns:
        X = X.drop(columns=["state"])
    return pd.get_dummies(X, columns=cat_cols, dtype=int)
