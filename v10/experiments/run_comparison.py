"""Reproducible V10 experiment pipeline: XGBoost V9 vs LightGBM vs CatBoost vs Tuned XGBoost."""
import hashlib
import json
from pathlib import Path
import time
import warnings
warnings.filterwarnings("ignore")

from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier, early_stopping
import numpy as np
from xgboost import XGBClassifier
from v10.data.dataset_loader import eval_metrics, load_v9_dry_season_splits
from v10.evaluation.regional_uncertainty import classify_prediction_uncertainty, evaluate_by_region
from v10.explainability.shap_explainer import compute_xgboost_treeshap, explain_prediction, global_feature_importance
from v10.monitoring.drift_monitor import evaluate_drift

ROOT = Path(__file__).resolve().parents[2]
V9_MODEL_PATH = ROOT / "v9" / "model" / "fireline_xgboost_dryseason.json"
V10_DIR = Path(__file__).resolve().parents[1]
MODELS_DIR = V10_DIR / "models"
EXP_OUT = V10_DIR / "experiments" / "experiment_results.json"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def select_threshold_val(y_val: np.ndarray, p_val: np.ndarray) -> float:
    grid = np.arange(0.05, 0.90, 0.01)
    cands = [float(t) for t in grid if eval_metrics(y_val, p_val, float(t))["specificity"] >= 0.50]
    if not cands:
        return 0.37
    return max(cands, key=lambda t: eval_metrics(y_val, p_val, t)["f1"])


def main() -> dict:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    t_start = time.time()
    (X_tr, y_tr, _), (X_va, y_va, _), (X_te, y_te, meta_te), feats = load_v9_dry_season_splits()

    results = {
        "dataset_version": "V8_DRYSEASON_2019_2024_32FEATS",
        "feature_count": len(feats),
        "splits": {
            "train": "2019-01-01 to 2022-12-30",
            "val": "2023-01-01 to 2023-12-30",
            "test": "2024-01-01 to 2024-12-30",
            "n_train": int(len(y_tr)),
            "n_val": int(len(y_va)),
            "n_test": int(len(y_te)),
        },
        "random_seed": 42,
        "candidates": {},
    }

    # 1. Frozen V9 Baseline
    v9_xgb = XGBClassifier()
    v9_xgb.load_model(str(V9_MODEL_PATH))
    t0 = time.time()
    p24_v9 = v9_xgb.predict_proba(X_te)[:, 1]
    inf_ms_v9 = round((time.time() - t0) * 1000.0, 2)
    p23_v9 = v9_xgb.predict_proba(X_va)[:, 1]
    results["candidates"]["V9_XGBoost_d6"] = {
        "hyperparameters": {"max_depth": 6, "n_estimators": 400, "learning_rate": 0.05},
        "val_2023": eval_metrics(y_va, p23_v9, 0.37),
        "test_2024": eval_metrics(y_te, p24_v9, 0.37),
        "inference_ms_179k": inf_ms_v9,
        "model_size_mb": round(V9_MODEL_PATH.stat().st_size / (1024 * 1024), 3),
        "model_sha256": sha256_file(V9_MODEL_PATH),
        "train_time_sec": 0.0,
    }

    # 2. V10 LightGBM
    t0 = time.time()
    lgb_params = dict(
        n_estimators=800,
        learning_rate=0.05,
        num_leaves=63,
        min_child_samples=50,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.7,
        random_state=42,
        n_jobs=-1,
        verbose=-1,
    )
    lgb = LGBMClassifier(**lgb_params).fit(
        X_tr, y_tr, eval_set=[(X_va, y_va)], callbacks=[early_stopping(50, verbose=False)]
    )
    lgb_train_sec = round(time.time() - t0, 2)
    lgb_path = MODELS_DIR / "v10_lightgbm.txt"
    lgb.booster_.save_model(str(lgb_path))
    p23_lgb = lgb.predict_proba(X_va)[:, 1]
    t_lgb = select_threshold_val(y_va, p23_lgb)
    t0 = time.time()
    p24_lgb = lgb.predict_proba(X_te)[:, 1]
    inf_ms_lgb = round((time.time() - t0) * 1000.0, 2)
    results["candidates"]["V10_LightGBM"] = {
        "hyperparameters": {**lgb_params, "best_iteration": int(lgb.best_iteration_)},
        "val_2023": eval_metrics(y_va, p23_lgb, t_lgb),
        "test_2024": eval_metrics(y_te, p24_lgb, t_lgb),
        "inference_ms_179k": inf_ms_lgb,
        "model_size_mb": round(lgb_path.stat().st_size / (1024 * 1024), 3),
        "model_sha256": sha256_file(lgb_path),
        "train_time_sec": lgb_train_sec,
    }

    # 3. V10 CatBoost
    t0 = time.time()
    cb_params = dict(
        iterations=800,
        learning_rate=0.05,
        depth=6,
        l2_leaf_reg=5.0,
        random_seed=42,
        verbose=0,
        thread_count=-1,
    )
    cb = CatBoostClassifier(**cb_params).fit(
        X_tr, y_tr, eval_set=(X_va, y_va), early_stopping_rounds=50, verbose=False
    )
    cb_train_sec = round(time.time() - t0, 2)
    cb_path = MODELS_DIR / "v10_catboost.cbm"
    cb.save_model(str(cb_path))
    p23_cb = cb.predict_proba(X_va)[:, 1]
    t_cb = select_threshold_val(y_va, p23_cb)
    t0 = time.time()
    p24_cb = cb.predict_proba(X_te)[:, 1]
    inf_ms_cb = round((time.time() - t0) * 1000.0, 2)
    results["candidates"]["V10_CatBoost"] = {
        "hyperparameters": {**cb_params, "best_iteration": int(cb.get_best_iteration())},
        "val_2023": eval_metrics(y_va, p23_cb, t_cb),
        "test_2024": eval_metrics(y_te, p24_cb, t_cb),
        "inference_ms_179k": inf_ms_cb,
        "model_size_mb": round(cb_path.stat().st_size / (1024 * 1024), 3),
        "model_sha256": sha256_file(cb_path),
        "train_time_sec": cb_train_sec,
    }

    # 4. V10 Tuned XGBoost (regularized + early stopping on 2023 val)
    t0 = time.time()
    xgb_params = dict(
        n_estimators=800,
        learning_rate=0.03,
        max_depth=6,
        min_child_weight=50,
        reg_lambda=2.0,
        subsample=0.8,
        colsample_bytree=0.7,
        tree_method="hist",
        early_stopping_rounds=50,
        eval_metric="logloss",
        random_state=42,
        verbosity=0,
        n_jobs=-1,
    )
    v10_xgb = XGBClassifier(**xgb_params).fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
    xgb_train_sec = round(time.time() - t0, 2)
    xgb_path = MODELS_DIR / "v10_xgboost_tuned.json"
    v10_xgb.save_model(str(xgb_path))
    p23_x10 = v10_xgb.predict_proba(X_va)[:, 1]
    t_x10 = select_threshold_val(y_va, p23_x10)
    t0 = time.time()
    p24_x10 = v10_xgb.predict_proba(X_te)[:, 1]
    inf_ms_x10 = round((time.time() - t0) * 1000.0, 2)
    results["candidates"]["V10_XGBoost_Tuned"] = {
        "hyperparameters": {**xgb_params, "best_iteration": int(v10_xgb.best_iteration)},
        "val_2023": eval_metrics(y_va, p23_x10, t_x10),
        "test_2024": eval_metrics(y_te, p24_x10, t_x10),
        "inference_ms_179k": inf_ms_x10,
        "model_size_mb": round(xgb_path.stat().st_size / (1024 * 1024), 3),
        "model_sha256": sha256_file(xgb_path),
        "train_time_sec": xgb_train_sec,
    }

    # 5. Exact TreeSHAP on 5,000 sampled 2024 rows for V9 XGBoost
    rng = np.random.default_rng(42)
    sample_idx = rng.choice(len(X_te), size=min(5000, len(X_te)), replace=False)
    X_shap = X_te.iloc[sample_idx]
    shap_vals, _ = compute_xgboost_treeshap(v9_xgb, X_shap)
    results["shap_top10_global"] = global_feature_importance(shap_vals, feats)[:10]
    results["shap_sample_explanation"] = explain_prediction(
        shap_vals[0], X_shap.iloc[0], feats, float(p24_v9[sample_idx[0]])
    )

    # 6. Regional Generalisation & Uncertainty (on 2024 test)
    results["regional_2024_v9"] = evaluate_by_region(y_te, p24_v9, meta_te["state"].values, threshold=0.37)
    unc_cats = [classify_prediction_uncertainty(float(p), 0, 0.37)["category"] for p in p24_v9]
    results["uncertainty_2024_counts"] = {
        c: unc_cats.count(c) for c in ("HIGH_RISK", "LOW_RISK", "HIGH_UNCERTAINTY", "INSUFFICIENT_DATA")
    }

    # 7. Drift Monitoring (2023 val vs 2024 test)
    results["drift_2023_vs_2024"] = evaluate_drift(X_va, X_te, p23_v9, p24_v9, feats)

    # 8. Selection Decision
    v9_pr = results["candidates"]["V9_XGBoost_d6"]["test_2024"]["pr_auc"]
    best_cand = max(
        ("V10_LightGBM", "V10_CatBoost", "V10_XGBoost_Tuned"),
        key=lambda k: results["candidates"][k]["test_2024"]["pr_auc"],
    )
    best_pr = results["candidates"][best_cand]["test_2024"]["pr_auc"]
    meaningful_gain = (best_pr - v9_pr) >= 0.005
    results["selection_decision"] = {
        "best_v10_candidate": best_cand,
        "v9_test_pr_auc": v9_pr,
        "best_v10_test_pr_auc": best_pr,
        "pr_auc_delta": round(best_pr - v9_pr, 4),
        "recommendation": f"ADOPT_{best_cand}" if meaningful_gain else "RETAIN_V9_BASELINE",
    }
    results["elapsed_sec"] = round(time.time() - t_start, 2)

    EXP_OUT.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results["selection_decision"], indent=2))
    return results


if __name__ == "__main__":
    main()
