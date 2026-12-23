"""V10 dataset loader reusing V8/V9 dry-season dataset and exact 32-feature contract."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)

ROOT = Path(__file__).resolve().parents[2]
V8_DIR = ROOT / "v8"
V9_CONTRACT = ROOT / "v9" / "model" / "model_contract.json"


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        m = (y_prob >= bins[i]) & (y_prob < bins[i + 1] if i < n_bins - 1 else y_prob <= bins[i + 1])
        if m.sum() > 0:
            ece += (m.sum() / len(y_true)) * abs(y_true[m].mean() - y_prob[m].mean())
    return float(ece)


def eval_metrics(yt: np.ndarray, p: np.ndarray, t: float) -> dict:
    q = p >= t
    tn, fp, fn, tp = confusion_matrix(yt, q, labels=[0, 1]).ravel()
    return {
        "n": int(len(yt)),
        "positives": int(yt.sum()),
        "pos_rate": round(float(yt.mean()), 4),
        "pr_auc": round(float(average_precision_score(yt, p)), 4),
        "roc_auc": round(float(roc_auc_score(yt, p)), 4),
        "brier": round(float(brier_score_loss(yt, p)), 4),
        "log_loss": round(float(log_loss(yt, np.clip(p, 1e-6, 1 - 1e-6))), 4),
        "ece": round(compute_ece(yt, p), 4),
        "threshold": round(float(t), 4),
        "precision": round(float(precision_score(yt, q, zero_division=0)), 4),
        "recall": round(float(recall_score(yt, q, zero_division=0)), 4),
        "f1": round(float(f1_score(yt, q, zero_division=0)), 4),
        "specificity": round(float(tn / max(tn + fp, 1)), 4),
        "balanced_accuracy": round(float(balanced_accuracy_score(yt, q)), 4),
    }


def load_v9_dry_season_splits():
    """Load exact V9 dry-season train (2019-2022), val (2023), and test (2024) splits."""
    loc = pd.read_csv(V8_DIR / "forest_fire_location_day_v8.csv", parse_dates=["obs_date"])
    env = pd.read_csv(V8_DIR / "forest_environmental_features.csv", parse_dates=["obs_date"])

    df = loc[
        [
            "record_id",
            "obs_date",
            "grid_0_5deg_id",
            "latitude",
            "longitude",
            "state",
            "forest_area_km2",
            "forest_coverage_pct",
            "target_fire_next_24h",
        ]
    ].merge(
        env.drop(
            columns=[
                "grid_0_5deg_id",
                "obs_date",
                "prediction_timestamp_utc",
                "env_source",
                "env_spatial_res",
                "env_temporal_res",
            ]
        ),
        on="record_id",
        how="inner",
    )

    es = 0.6108 * np.exp(17.27 * df["T2M"] / (df["T2M"] + 237.3))
    df["vpd_kpa"] = es * (1.0 - df["RH2M"] / 100.0)
    df["temp_range_c"] = df["T2M_MAX"] - df["T2M_MIN"]
    df["wind_sin"] = np.sin(np.deg2rad(df["WD10M"]))
    df["wind_cos"] = np.cos(np.deg2rad(df["WD10M"]))
    df["precip_ratio_7_30"] = df["nasa_precip_7d_mm"] / (df["nasa_precip_30d_mm"] + 1.0)
    doy_rad = 2.0 * np.pi * df["obs_date"].dt.dayofyear / 365.25
    df["season_sin"] = np.sin(doy_rad)
    df["season_cos"] = np.cos(doy_rad)

    contract = json.loads(V9_CONTRACT.read_text(encoding="utf-8"))
    feats = [f["name"] for f in contract["features"]]

    known = df[df["target_fire_next_24h"].notna()].copy()
    known["y"] = known["target_fire_next_24h"].astype(int)
    m_col = known["obs_date"].dt.month
    d_col = known["obs_date"]
    is_may31 = (m_col == 5) & (d_col.dt.day == 31)
    dry = known[~m_col.isin([6, 7, 8, 9]) & ~is_may31].copy()

    tr_mask = (dry["obs_date"] >= "2019-01-01") & (dry["obs_date"] <= "2022-12-30")
    va_mask = (dry["obs_date"] >= "2023-01-01") & (dry["obs_date"] <= "2023-12-30")
    te_mask = (dry["obs_date"] >= "2024-01-01") & (dry["obs_date"] <= "2024-12-30")

    meta_cols = ["record_id", "obs_date", "grid_0_5deg_id", "state", "latitude", "longitude"]
    return (
        (dry.loc[tr_mask, feats], dry.loc[tr_mask, "y"].values, dry.loc[tr_mask, meta_cols]),
        (dry.loc[va_mask, feats], dry.loc[va_mask, "y"].values, dry.loc[va_mask, meta_cols]),
        (dry.loc[te_mask, feats], dry.loc[te_mask, "y"].values, dry.loc[te_mask, meta_cols]),
        feats,
    )
