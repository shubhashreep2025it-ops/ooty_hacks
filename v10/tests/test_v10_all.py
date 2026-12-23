"""Comprehensive V10 unit & integration tests."""
from datetime import datetime, timedelta, timezone
from unittest.mock import patch
import numpy as np
import pandas as pd
import pytest
from xgboost import XGBClassifier
from v10.data.open_meteo_client import fetch_open_meteo_forecast, validate_forecast_timestamps
from v10.data.sentinel2_client import (
    Sentinel2Observation,
    compute_spectral_indices,
    validate_sentinel2_observation,
)
from v10.evaluation.regional_uncertainty import classify_prediction_uncertainty, evaluate_by_region
from v10.explainability.shap_explainer import (
    compute_xgboost_treeshap,
    explain_prediction,
    global_feature_importance,
)
from v10.features.feature_contract import (
    load_contract_features,
    validate_feature_matrix,
    validate_prediction_date,
)
from v10.monitoring.drift_monitor import compute_psi, evaluate_drift
from v9.data_pipeline.config import MODEL_PATH


def test_v10_feature_contract_and_missing_values():
    feats = load_contract_features()
    assert len(feats) == 32
    X = pd.DataFrame(np.zeros((2, 32)), columns=feats)
    X.loc[0, "GWETROOT"] = np.nan  # Non-critical coastal/island NaN allowed
    X.loc[1, "T2M"] = np.nan       # Critical weather NaN flagged
    val = validate_feature_matrix(X)
    assert val["valid_contract"] is True
    assert val["eligible_for_prediction_mask"] == [True, False]


def test_v10_model_loading_and_prediction_consistency():
    model = XGBClassifier()
    model.load_model(str(MODEL_PATH))
    feats = load_contract_features()
    X = pd.DataFrame(np.zeros((3, 32)), columns=feats)
    p1 = model.predict_proba(X)[:, 1]
    p2 = model.predict_proba(X)[:, 1]
    assert np.all((p1 >= 0.0) & (p1 <= 1.0))
    assert np.allclose(p1, p2, atol=1e-12)


def test_v10_forecast_timestamp_validation_and_unavailable():
    cutoff = datetime(2024, 3, 15, 23, 59, 59, tzinfo=timezone.utc)
    ok = validate_forecast_timestamps(
        issue_time_utc=cutoff - timedelta(hours=1),
        valid_time_utc=cutoff + timedelta(hours=12),
        prediction_cutoff_utc=cutoff,
    )
    assert ok["valid"] is True

    with pytest.raises(ValueError, match="Temporal leakage"):
        validate_forecast_timestamps(cutoff + timedelta(minutes=1), cutoff + timedelta(hours=12), cutoff)

    with pytest.raises(ValueError, match="valid_time_utc"):
        validate_forecast_timestamps(cutoff - timedelta(hours=2), cutoff - timedelta(hours=1), cutoff)

    with patch("v10.data.open_meteo_client.requests.get", side_effect=ConnectionError("Offline")):
        res = fetch_open_meteo_forecast(23.25, 77.25)
        assert res["status"] == "UNAVAILABLE"
        assert res["data"] is None


def test_v10_sentinel2_timestamp_cloud_and_indices():
    cutoff = datetime(2024, 3, 15, 23, 59, 59, tzinfo=timezone.utc)
    idx = compute_spectral_indices(b02=0.04, b04=0.06, b08=0.36, b11=0.18)
    assert 0.7 < idx["ndvi"] < 0.75
    assert 0.3 < idx["ndmi"] < 0.35

    good = Sentinel2Observation("C1", cutoff - timedelta(days=2), 10.0, **idx)
    assert validate_sentinel2_observation(good, cutoff)["status"] == "VALID"

    cloudy = Sentinel2Observation("C1", cutoff - timedelta(days=2), 65.0, **idx)
    out_cloudy = validate_sentinel2_observation(cloudy, cutoff)
    assert out_cloudy["status"] == "CLOUD_CONTAMINATED"
    assert out_cloudy["ndvi"] is None

    missing = Sentinel2Observation("C1", None, None)
    assert validate_sentinel2_observation(missing, cutoff)["status"] == "MISSING_IMAGERY"

    future = Sentinel2Observation("C1", cutoff + timedelta(hours=1), 5.0, **idx)
    with pytest.raises(ValueError, match="Temporal leakage"):
        validate_sentinel2_observation(future, cutoff)


def test_v10_seasonal_gate():
    assert validate_prediction_date("2024-03-15")["supported"] is True
    assert validate_prediction_date("2024-05-31")["supported"] is False
    assert validate_prediction_date("2024-07-15")["status"] == "MONSOON_OUT_OF_SCOPE_CLOUD_UNCERTAIN"


def test_v10_shap_explainability():
    model = XGBClassifier()
    model.load_model(str(MODEL_PATH))
    feats = load_contract_features()
    X = pd.DataFrame(np.zeros((2, 32)), columns=feats)
    shap_vals, base_vals = compute_xgboost_treeshap(model, X)
    assert shap_vals.shape == (2, 32)
    assert len(base_vals) == 2

    imp = global_feature_importance(shap_vals, feats)
    assert len(imp) == 32
    exp = explain_prediction(shap_vals[0], X.iloc[0], feats, 0.25, top_k=5)
    assert len(exp["top_contributors"]) == 5
    assert "not proof of fire causation" in exp["disclaimer"]


def test_v10_drift_detection_and_no_auto_retrain():
    feats = load_contract_features()
    rng = np.random.default_rng(42)
    ref_X = pd.DataFrame(rng.normal(0.0, 1.0, size=(500, 32)), columns=feats)
    cur_X = ref_X.copy()
    cur_X["T2M"] = cur_X["T2M"] + 3.0  # Strong distribution shift
    ref_p = rng.uniform(0.05, 0.4, size=500)
    cur_p = rng.uniform(0.4, 0.9, size=500)

    assert compute_psi(ref_X["T2M"].values, cur_X["T2M"].values) > 0.25
    report = evaluate_drift(ref_X, cur_X, ref_p, cur_p, feats)
    assert report["overall_status"] == "DRIFT_ALERT"
    assert report["auto_retrain_triggered"] is False


def test_v10_uncertainty_and_regional_evaluation():
    assert classify_prediction_uncertainty(None, 0)["category"] == "INSUFFICIENT_DATA"
    assert classify_prediction_uncertainty(0.8, 1)["category"] == "INSUFFICIENT_DATA"
    assert classify_prediction_uncertainty(0.38, 0, threshold=0.37)["category"] == "HIGH_UNCERTAINTY"
    assert classify_prediction_uncertainty(0.75, 0, threshold=0.37)["category"] == "HIGH_RISK"
    assert classify_prediction_uncertainty(0.10, 0, threshold=0.37)["category"] == "LOW_RISK"

    yt = np.array([1, 0, 1, 0, 0, 0])
    yp = np.array([0.8, 0.1, 0.6, 0.2, 0.3, 0.1])
    states = ["Punjab", "Punjab", "Andaman and Nicobar Islands", "Madhya Pradesh", "Madhya Pradesh", "Madhya Pradesh"]
    reg = evaluate_by_region(yt, yp, states, threshold=0.37, min_samples=100, min_positives=10)
    assert reg["North Plains"]["insufficient_sample"] is True
    assert reg["Islands"]["insufficient_sample"] is True


def test_v10_experiment_reproducibility_and_saved_models():
    import json
    from pathlib import Path
    from catboost import CatBoostClassifier
    import lightgbm as lgb

    res_path = Path(__file__).resolve().parents[1] / "experiments" / "experiment_results.json"
    assert res_path.exists()
    data = json.loads(res_path.read_text(encoding="utf-8"))
    assert data["feature_count"] == 32
    assert data["splits"]["n_train"] == 719704
    assert data["splits"]["n_val"] == 179162
    assert data["splits"]["n_test"] == 179894
    assert data["selection_decision"]["recommendation"] == "RETAIN_V9_BASELINE"

    models_dir = Path(__file__).resolve().parents[1] / "models"
    feats = load_contract_features()
    X = pd.DataFrame(np.zeros((2, 32)), columns=feats)

    booster = lgb.Booster(model_file=str(models_dir / "v10_lightgbm.txt"))
    assert booster.predict(X).shape == (2,)

    cb = CatBoostClassifier()
    cb.load_model(str(models_dir / "v10_catboost.cbm"))
    assert cb.predict_proba(X).shape == (2, 2)

    xgb_t = XGBClassifier()
    xgb_t.load_model(str(models_dir / "v10_xgboost_tuned.json"))
    assert xgb_t.predict_proba(X).shape == (2, 2)
