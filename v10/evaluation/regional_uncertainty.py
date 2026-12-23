"""Regional generalisation evaluation and prediction uncertainty classification."""
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, f1_score, precision_score, recall_score, roc_auc_score

STATE_TO_REGION = {
    "Punjab": "North Plains",
    "Haryana": "North Plains",
    "Delhi": "North Plains",
    "Chandigarh": "North Plains",
    "Uttar Pradesh": "North Plains",
    "Bihar": "North Plains",
    "Andaman and Nicobar Islands": "Islands",
    "Lakshadweep": "Islands",
    "Jammu and Kashmir": "Western Himalayas",
    "Himachal Pradesh": "Western Himalayas",
    "Uttarakhand": "Western Himalayas",
    "Ladakh": "Western Himalayas",
    "Madhya Pradesh": "Central India",
    "Chhattisgarh": "Central India",
    "Maharashtra": "Central India",
    "Odisha": "Eastern India",
    "Jharkhand": "Eastern India",
    "West Bengal": "Eastern India",
    "Assam": "Northeast",
    "Arunachal Pradesh": "Northeast",
    "Manipur": "Northeast",
    "Meghalaya": "Northeast",
    "Mizoram": "Northeast",
    "Nagaland": "Northeast",
    "Sikkim": "Northeast",
    "Tripura": "Northeast",
    "Rajasthan": "West & Arid",
    "Gujarat": "West & Arid",
    "Goa": "Western Ghats & South",
    "Karnataka": "Western Ghats & South",
    "Kerala": "Western Ghats & South",
    "Tamil Nadu": "Western Ghats & South",
    "Andhra Pradesh": "Western Ghats & South",
    "Telangana": "Western Ghats & South",
}


def evaluate_by_region(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    states: pd.Series | list[str],
    threshold: float = 0.37,
    min_samples: int = 200,
    min_positives: int = 20,
) -> dict[str, dict]:
    regions = pd.Series(states).map(lambda s: STATE_TO_REGION.get(str(s), "Other")).values
    results = {}
    for reg in sorted(set(regions)):
        m = regions == reg
        yt = y_true[m]
        yp = y_prob[m]
        pos = int(yt.sum())
        n = int(len(yt))
        insufficient = (n < min_samples) or (pos < min_positives)
        q = yp >= threshold
        results[reg] = {
            "n": n,
            "positives": pos,
            "pos_rate": round(float(yt.mean()), 4),
            "pr_auc": round(float(average_precision_score(yt, yp)), 4) if pos > 0 else None,
            "roc_auc": round(float(roc_auc_score(yt, yp)), 4) if (0 < pos < n) else None,
            "f1": round(float(f1_score(yt, q, zero_division=0)), 4),
            "precision": round(float(precision_score(yt, q, zero_division=0)), 4),
            "recall": round(float(recall_score(yt, q, zero_division=0)), 4),
            "brier": round(float(brier_score_loss(yt, yp)), 4),
            "insufficient_sample": insufficient,
        }
    return results


def classify_prediction_uncertainty(
    prob: float | None,
    missing_critical_count: int = 0,
    threshold: float = 0.37,
    margin: float = 0.10,
) -> dict:
    """Distinguish HIGH_RISK, LOW_RISK, HIGH_UNCERTAINTY, and INSUFFICIENT_DATA."""
    if prob is None or np.isnan(prob) or missing_critical_count > 0:
        return {
            "category": "INSUFFICIENT_DATA",
            "uncertainty_score": 1.0,
            "note": "Critical input features missing; prediction withheld.",
        }

    p = float(prob)
    dist = abs(p - threshold)
    uncertainty_score = round(float(max(0.0, 1.0 - dist / max(threshold, 1.0 - threshold))), 4)
    if dist <= margin:
        cat = "HIGH_UNCERTAINTY"
    elif p >= threshold + margin:
        cat = "HIGH_RISK"
    else:
        cat = "LOW_RISK"

    return {
        "category": cat,
        "uncertainty_score": uncertainty_score,
        "note": "Boundary uncertainty reflects model margin, not confirmed fire probability.",
    }
