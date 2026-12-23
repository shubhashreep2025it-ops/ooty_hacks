"""Exact TreeSHAP explainability for XGBoost/LightGBM/CatBoost predictions (non-causal associations)."""
import numpy as np
import pandas as pd
import xgboost as xgb


def compute_xgboost_treeshap(model, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact TreeSHAP contributions via XGBoost pred_contribs=True."""
    dm = xgb.DMatrix(X)
    contribs = model.get_booster().predict(dm, pred_contribs=True)
    shap_values = contribs[:, :-1]
    base_values = contribs[:, -1]
    return shap_values, base_values


def global_feature_importance(shap_values: np.ndarray, feature_names: list[str]) -> list[dict]:
    mean_abs = np.mean(np.abs(shap_values), axis=0)
    ranked = sorted(
        [{"feature": f, "mean_abs_shap": round(float(v), 5)} for f, v in zip(feature_names, mean_abs)],
        key=lambda d: d["mean_abs_shap"],
        reverse=True,
    )
    return ranked


def explain_prediction(
    shap_row: np.ndarray,
    x_row: pd.Series | np.ndarray,
    feature_names: list[str],
    probability: float,
    top_k: int = 5,
) -> dict:
    vals = x_row.values if isinstance(x_row, pd.Series) else np.asarray(x_row)
    items = [
        {
            "feature": f,
            "value": None if np.isnan(float(v)) else round(float(v), 4),
            "shap_contribution": round(float(s), 5),
            "direction": "increases_risk" if s >= 0 else "decreases_risk",
        }
        for f, v, s in zip(feature_names, vals, shap_row)
    ]
    top = sorted(items, key=lambda d: abs(d["shap_contribution"]), reverse=True)[:top_k]
    top_text = ", ".join(f"{t['feature']} ({t['shap_contribution']:+.3f})" for t in top[:3])
    return {
        "probability": round(float(probability), 4),
        "top_contributors": top,
        "summary": f"Predicted probability {probability:.3f}; top associated features: {top_text}.",
        "disclaimer": "SHAP contributions reflect model feature associations, not proof of fire causation.",
    }
