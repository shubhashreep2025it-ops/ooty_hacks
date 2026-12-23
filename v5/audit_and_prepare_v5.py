"""FIRELINE v5 Phases 3, 4 & 5:
- Phase 3: Verified environmental feature engineering
- Phase 4: Data quality, missingness, coverage, outlier & provenance audit
- Phase 5: Controlled chronological OOF & 2024 reference comparison (CatBoost v3 vs Enriched v5)
"""
import json
import sys
import warnings
warnings.filterwarnings("ignore")

from pathlib import Path
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss, log_loss

ROOT = Path(__file__).resolve().parents[1]
V5_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from pipeline import clean, feats, get_season

ENRICHED_PATH = ROOT / "dataset" / "india_wildfire_enriched_v5.pkl"


ORIG_COLS = [
    "record_id", "date", "split", "state", "latitude", "longitude", "tmax_c", "tmin_c", "tavg_c",
    "relative_humidity_pct", "dew_point_c", "wind_speed_m_s", "wind_max_m_s", "wind_gust_m_s",
    "wind_direction_deg", "rainfall_daily_mm", "rainfall_prev_7d_mm", "rainfall_prev_30d_mm",
    "temperature_anomaly_c", "rainfall_anomaly_z", "drought_index", "spi", "ndvi", "evi",
    "vegetation_type", "fuel_moisture_live_pct", "fuel_moisture_dead_pct", "soil_moisture_pct",
    "vegetation_dryness_index", "elevation_m", "slope_deg", "terrain_type", "soil_type",
    "population_density_per_km2", "distance_to_road_km", "distance_to_village_km",
    "distance_to_settlement_km", "distance_to_farmland_km", "tourism_activity",
    "lightning_count_prev_24h", "thunderstorm", "fire_count_prev_5yr", "drought_count_prev_5yr",
    "fire_next_24h", "month", "year", "day_of_year", "is_synthetic", "data_origin", "source_record_id"
]


def engineer_v5_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create scientifically meaningful features strictly from verified NASA POWER + Copernicus DEM."""
    X_base = feats(clean(df[ORIG_COLS]), eng=True, coords=False, drop_state=True)
    X_v5 = X_base.copy()

    # Verified Copernicus DEM GLO-90 elevation (41.7% non-missing)
    X_v5["dem_elevation_m"] = df["dem_elevation_m"].values

    # Verified NASA POWER causal meteorological & radiative features
    X_v5["nasa_solar_rad_mj"] = df["nasa_solar_rad_mj"].values
    X_v5["nasa_solar_rad_7d_mean"] = df["nasa_solar_rad_7d_mean"].values
    X_v5["nasa_precip_mm"] = df["nasa_precip_mm"].values
    X_v5["nasa_precip_7d_mm"] = df["nasa_precip_7d_mm"].values
    X_v5["nasa_precip_14d_mm"] = df["nasa_precip_14d_mm"].values
    X_v5["nasa_precip_30d_mm"] = df["nasa_precip_30d_mm"].values
    X_v5["nasa_precip_90d_mm"] = df["nasa_precip_90d_mm"].values
    X_v5["nasa_precip_ratio_7_30"] = df["nasa_precip_7d_mm"].values / (df["nasa_precip_30d_mm"].values + 1.0)
    X_v5["nasa_cdd_days"] = df["nasa_cdd_days"].values
    X_v5["nasa_tmax_7d_mean"] = df["nasa_tmax_7d_mean"].values
    X_v5["nasa_rh_7d_mean"] = df["nasa_rh_7d_mean"].values
    X_v5["nasa_rh_30d_mean"] = df["nasa_rh_30d_mean"].values
    X_v5["nasa_gwet_top"] = df["nasa_gwet_top"].values
    X_v5["nasa_gwet_root"] = df["nasa_gwet_root"].values
    X_v5["nasa_gwet_top_7d_delta"] = df["nasa_gwet_top_7d_delta"].values

    # Seasonal x solar/moisture interactions
    X_v5["sin_x_solar"] = X_base["season_sin"].values * df["nasa_solar_rad_mj"].fillna(0).values
    X_v5["cos_x_solar"] = X_base["season_cos"].values * df["nasa_solar_rad_mj"].fillna(0).values
    return X_v5


def run_quality_audit(df: pd.DataFrame) -> dict:
    new_cols = [
        "dem_elevation_m", "dem_slope_deg", "dem_aspect_deg",
        "nasa_solar_rad_mj", "nasa_precip_mm", "nasa_precip_7d_mm", "nasa_precip_14d_mm",
        "nasa_precip_30d_mm", "nasa_precip_90d_mm", "nasa_cdd_days",
        "nasa_tmax_7d_mean", "nasa_rh_7d_mean", "nasa_rh_30d_mean",
        "nasa_gwet_top", "nasa_gwet_root", "nasa_gwet_top_7d_delta",
    ]
    missing_pct = {c: round(float(df[c].isna().mean() * 100), 3) for c in new_cols}
    stats = {}
    for c in new_cols:
        s = df[c].dropna()
        if len(s) == 0:
            stats[c] = {"min": None, "median": None, "p99": None, "max": None, "iqr_outliers": 0}
            continue
        q1, q3 = s.quantile(0.25), s.quantile(0.75)
        iqr = q3 - q1
        outliers = int(((s < q1 - 1.5 * iqr) | (s > q3 + 1.5 * iqr)).sum())
        stats[c] = {
            "min": round(float(s.min()), 3),
            "median": round(float(s.median()), 3),
            "p99": round(float(s.quantile(0.99)), 3),
            "max": round(float(s.max()), 3),
            "iqr_outliers": outliers,
        }
    # Single-feature AUC check on 2019-2023 to verify real signal vs target
    tr = df[df["date"].dt.year < 2024]
    aucs = {}
    for c in new_cols:
        s = tr[c].dropna()
        yt = tr.loc[s.index, "fire_next_24h"]
        if s.nunique() > 1:
            a = roc_auc_score(yt, s)
            aucs[c] = round(float(max(a, 1 - a)), 4)

    audit = {
        "total_rows": int(len(df)),
        "duplicate_record_ids": int(df["record_id"].duplicated().sum()),
        "date_min": str(df["date"].min().date()),
        "date_max": str(df["date"].max().date()),
        "states_covered": int(df["state"].nunique()),
        "lat_range": [round(float(df["latitude"].min()), 4), round(float(df["latitude"].max()), 4)],
        "lon_range": [round(float(df["longitude"].min()), 4), round(float(df["longitude"].max()), 4)],
        "missing_pct": missing_pct,
        "summary_stats": stats,
        "single_feature_auc_2019_2023": aucs,
        "sources": {
            "dem": df["env_dem_source"].value_counts().to_dict(),
            "power": df["env_power_source"].value_counts().to_dict(),
        },
    }
    return audit


def controlled_experiment(df: pd.DataFrame) -> dict:
    year = df["date"].dt.year.values
    y = df["fire_next_24h"].values
    tr_full = year < 2024
    te_mask = year == 2024

    X_v3 = feats(clean(df[ORIG_COLS]), eng=True, coords=False, drop_state=True)
    X_v5 = engineer_v5_features(df)

    CAT_V3 = dict(iterations=450, learning_rate=0.017664394760743156, depth=4, l2_leaf_reg=6.587027797781973, random_seed=42, verbose=0)

    results = {}
    for label, X_df in [("CatBoost_v3_Original64", X_v3), ("CatBoost_v5_Enriched", X_v5)]:
        oof = np.zeros(len(df))
        oof_m = np.zeros(len(df), dtype=bool)
        for v in (2020, 2021, 2022, 2023):
            tr, va = year < v, year == v
            m = CatBoostClassifier(**CAT_V3).fit(X_df.iloc[tr], y[tr])
            oof[va] = m.predict_proba(X_df.iloc[va])[:, 1]
            oof_m[va] = True

        # Platt on OOF
        oc = np.clip(oof[oof_m], 1e-6, 1 - 1e-6)
        lr = LogisticRegression(C=1e6).fit(np.log(oc / (1 - oc))[:, None], y[oof_m])
        p_oof = lr.predict_proba(np.log(oc / (1 - oc))[:, None])[:, 1]

        m_full = CatBoostClassifier(**CAT_V3).fit(X_df.iloc[tr_full], y[tr_full])
        pt = np.clip(m_full.predict_proba(X_df.iloc[te_mask])[:, 1], 1e-6, 1 - 1e-6)
        p_te = lr.predict_proba(np.log(pt / (1 - pt))[:, None])[:, 1]

        results[label] = {
            "n_features": int(X_df.shape[1]),
            "oof_roc_auc": round(float(roc_auc_score(y[oof_m], p_oof)), 4),
            "oof_pr_auc": round(float(average_precision_score(y[oof_m], p_oof)), 4),
            "oof_brier": round(float(brier_score_loss(y[oof_m], p_oof)), 4),
            "test_2024_roc_auc": round(float(roc_auc_score(y[te_mask], p_te)), 4),
            "test_2024_pr_auc": round(float(average_precision_score(y[te_mask], p_te)), 4),
            "test_2024_brier": round(float(brier_score_loss(y[te_mask], p_te)), 4),
            "test_2024_logloss": round(float(log_loss(y[te_mask], np.clip(p_te, 1e-6, 1 - 1e-6))), 4),
        }
    return results


def main():
    df = pd.read_pickle(ENRICHED_PATH)
    audit = run_quality_audit(df)
    (V5_DIR / "v5_data_quality_audit.json").write_text(json.dumps(audit, indent=2))
    print("=== PHASE 4: DATA QUALITY AUDIT ===")
    print("Rows:", audit["total_rows"], "| Duplicate IDs:", audit["duplicate_record_ids"], "| States:", audit["states_covered"])
    print("Missing %:", audit["missing_pct"])
    print("Single-feature AUCs (2019-2023):", audit["single_feature_auc_2019_2023"])

    # Verify audit passes before Phase 5 controlled experiment
    assert audit["duplicate_record_ids"] == 0, "Duplicate record_ids found!"
    exp = controlled_experiment(df)
    (V5_DIR / "v5_controlled_experiment.json").write_text(json.dumps(exp, indent=2))
    print("\n=== PHASE 5: CONTROLLED EXPERIMENT (v3 vs Enriched v5) ===")
    print(json.dumps(exp, indent=2))


if __name__ == "__main__":
    main()
