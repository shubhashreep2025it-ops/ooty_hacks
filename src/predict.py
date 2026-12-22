"""python predict.py rows.csv   (columns as in the features sheet; date required) -> JSON"""
import sys, json
import numpy as np, pandas as pd
from xgboost import XGBClassifier
from pipeline import *

def predict(df):
    meta = json.load(open(ROOT / "models" / "model_metadata.json"))
    m = XGBClassifier(); m.load_model(ROOT / "models" / "xgboost_wildfire_model.json")
    df = df.copy(); df["date"] = pd.to_datetime(df["date"])
    for c in META + ["fire_next_24h", "pdate"]:
        if c not in df.columns: df[c] = 0 if c not in ("date",) else df[c]
    X = feats(clean(df), True, False).reindex(columns=meta["features"], fill_value=0)
    raw = np.clip(m.predict_proba(X)[:, 1], 1e-6, 1 - 1e-6)
    p = 1 / (1 + np.exp(-(meta["platt"]["a"] * np.log(raw / (1 - raw)) + meta["platt"]["b"])))
    lo, mid, hi = meta["thresholds"]["max_f1"], meta["thresholds"]["max_f1"], meta["thresholds"]["max_accuracy"]
    return [{"fire_probability": round(float(v), 4), "prediction": int(v >= mid), "prediction_window": "Next 24 hours",
             "risk_category": "High" if v >= hi else "Moderate" if v >= lo else "Low",
             "note": "Model estimate, not a confirmed fire."} for v in p]

if __name__ == "__main__":
    if len(sys.argv) < 2: sys.exit("Usage: python predict.py rows.csv")
    try: print(json.dumps(predict(pd.read_csv(sys.argv[1])), indent=2))
    except (FileNotFoundError, KeyError, ValueError) as e: sys.exit(f"Error: {e}")
