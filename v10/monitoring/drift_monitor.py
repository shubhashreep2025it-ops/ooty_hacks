"""Model drift monitoring (PSI, probability shift, missingness) without automatic retraining."""
import numpy as np
import pandas as pd


def compute_psi(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> float:
    exp_clean = expected[~np.isnan(expected)]
    act_clean = actual[~np.isnan(actual)]
    if len(exp_clean) == 0 or len(act_clean) == 0:
        return 0.0
    quantiles = np.linspace(0, 100, bins + 1)
    edges = np.unique(np.percentile(exp_clean, quantiles))
    if len(edges) < 2:
        return 0.0
    edges[0] = -np.inf
    edges[-1] = np.inf
    exp_pct = np.histogram(exp_clean, bins=edges)[0] / len(exp_clean)
    act_pct = np.histogram(act_clean, bins=edges)[0] / len(act_clean)
    exp_pct = np.clip(exp_pct, 1e-4, None)
    act_pct = np.clip(act_pct, 1e-4, None)
    return float(np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct)))


def evaluate_drift(
    ref_X: pd.DataFrame,
    cur_X: pd.DataFrame,
    ref_probs: np.ndarray,
    cur_probs: np.ndarray,
    feature_names: list[str],
    psi_warn: float = 0.10,
    psi_alert: float = 0.25,
) -> dict:
    feature_psi = {}
    warnings = []
    alerts = []
    missing_rates = {}

    for col in feature_names:
        psi = compute_psi(ref_X[col].values.astype(float), cur_X[col].values.astype(float))
        feature_psi[col] = round(psi, 4)
        cur_miss = float(cur_X[col].isna().mean() * 100.0)
        missing_rates[col] = round(cur_miss, 3)
        if psi >= psi_alert:
            alerts.append(f"{col} PSI={psi:.3f}")
        elif psi >= psi_warn:
            warnings.append(f"{col} PSI={psi:.3f}")

    prob_psi = compute_psi(ref_probs, cur_probs)
    prob_mean_delta = float(np.mean(cur_probs) - np.mean(ref_probs))
    overall = "DRIFT_ALERT" if (alerts or prob_psi >= psi_alert) else ("WARNING" if (warnings or prob_psi >= psi_warn) else "OK")

    return {
        "overall_status": overall,
        "auto_retrain_triggered": False,
        "probability_psi": round(prob_psi, 4),
        "probability_mean_delta": round(prob_mean_delta, 4),
        "drifted_features_alert": alerts,
        "drifted_features_warning": warnings,
        "top_feature_psi": dict(sorted(feature_psi.items(), key=lambda kv: kv[1], reverse=True)[:10]),
        "missing_pct": missing_rates,
    }
