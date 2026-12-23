"""FIRELINE v4 Prediction Pipeline:
python predict.py rows.csv [--mode balanced|high_recall|high_precision] [--seasonal]
"""
import sys
import json
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from pipeline import META, clean, feats, get_season, ROOT


def predict(df: pd.DataFrame, mode: str = "balanced", seasonal_threshold: bool = False) -> list[dict]:
    meta = json.loads((ROOT / "models" / "model_metadata_v4.json").read_text())
    if mode not in meta["thresholds"]["global"]:
        raise ValueError(f"Invalid mode '{mode}'. Choose from {list(meta['thresholds']['global'].keys())}")

    m = CatBoostClassifier()
    m.load_model(str(ROOT / "models" / meta["model_file"]))

    df = df.copy()
    if "date" not in df.columns:
        raise KeyError("Input data must contain 'date' column.")
    df["date"] = pd.to_datetime(df["date"])
    for c in META + ["fire_next_24h"]:
        if c not in df.columns:
            df[c] = 0 if c != "date" else df[c]

    X = feats(clean(df), eng=True, coords=False, drop_state=True).reindex(columns=meta["features"], fill_value=0)
    raw = np.clip(m.predict_proba(X)[:, 1], 1e-6, 1 - 1e-6)
    p = 1.0 / (1.0 + np.exp(-(meta["platt"]["a"] * np.log(raw / (1.0 - raw)) + meta["platt"]["b"])))

    seasons = df["date"].dt.month.map(get_season).values
    hi = meta["thresholds"]["global"]["high_precision"]

    out = []
    for v, s in zip(p, seasons):
        thresh = meta["thresholds"]["seasonal"][mode][s] if seasonal_threshold else meta["thresholds"]["global"][mode]
        out.append({
            "fire_probability": round(float(v), 4),
            "season": s,
            "operating_mode": mode,
            "threshold_scope": "seasonal" if seasonal_threshold else "global",
            "threshold_used": round(float(thresh), 3),
            "prediction": int(v >= thresh),
            "prediction_window": "Next 24 hours",
            "risk_category": "High" if v >= hi else "Moderate" if v >= thresh else "Low",
            "note": "Model estimate, not a confirmed fire.",
        })
    return out


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit("Usage: python predict.py rows.csv [--mode balanced|high_recall|high_precision] [--seasonal]")
    use_seasonal = "--seasonal" in sys.argv
    mode = "balanced"
    if "--mode" in sys.argv:
        idx = sys.argv.index("--mode")
        if idx + 1 >= len(sys.argv):
            sys.exit("Error: --mode requires an argument")
        mode = sys.argv[idx + 1]
    try:
        print(json.dumps(predict(pd.read_csv(sys.argv[1]), mode=mode, seasonal_threshold=use_seasonal), indent=2))
    except (FileNotFoundError, KeyError, ValueError) as e:
        sys.exit(f"Error: {e}")
