"""FIRELINE v4: Complete Reproducible Benchmarking, Nested Threshold Study,
Calibration, Statistical Validation, and Artifact Generation.
Preserves all v3 artifacts untouched."""
import json
import sys
import warnings
warnings.filterwarnings("ignore")

from pathlib import Path
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from sklearn.ensemble import (
    ExtraTreesClassifier, RandomForestClassifier, HistGradientBoostingClassifier
)
from sklearn.linear_model import LogisticRegression
from sklearn.isotonic import IsotonicRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.model_selection import KFold
from sklearn.metrics import (
    roc_auc_score, average_precision_score, brier_score_loss, log_loss,
    accuracy_score, precision_score, recall_score, f1_score, balanced_accuracy_score,
    confusion_matrix
)

ROOT = Path(__file__).resolve().parents[1]
V4_DIR = Path(__file__).resolve().parent
MOD = ROOT / "models"
REP = ROOT / "reports"
sys.path.insert(0, str(ROOT / "src"))
from pipeline import clean, feats, get_season, load


def apply_platt(p: np.ndarray, a: float, b: float) -> np.ndarray:
    pc = np.clip(p, 1e-6, 1 - 1e-6)
    return 1.0 / (1.0 + np.exp(-(a * np.log(pc / (1.0 - pc)) + b)))


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        m = (y_prob >= bins[i]) & (y_prob < bins[i + 1] if i < n_bins - 1 else y_prob <= bins[i + 1])
        if m.sum() > 0:
            ece += (m.sum() / len(y_true)) * abs(y_true[m].mean() - y_prob[m].mean())
    return float(ece)


def f_beta(yt: np.ndarray, q: np.ndarray, beta: float) -> float:
    p = precision_score(yt, q, zero_division=0)
    r = recall_score(yt, q, zero_division=0)
    if p + r == 0:
        return 0.0
    return float((1 + beta**2) * p * r / (beta**2 * p + r))


def full_stats(yt: np.ndarray, q: np.ndarray, t: float | None = None) -> dict:
    tn, fp, fn, tp = confusion_matrix(yt, q, labels=[0, 1]).ravel()
    out = {
        "accuracy": float(accuracy_score(yt, q)),
        "precision": float(precision_score(yt, q, zero_division=0)),
        "recall": float(recall_score(yt, q, zero_division=0)),
        "f1": float(f1_score(yt, q, zero_division=0)),
        "specificity": float(tn / max(tn + fp, 1)),
        "balanced_accuracy": float(balanced_accuracy_score(yt, q)),
        "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
    }
    if t is not None:
        out["threshold"] = round(float(t), 4)
    return out


def select_thresholds_on_slice(p: np.ndarray, yt: np.ndarray, seas: np.ndarray) -> dict:
    """Select 3 operating modes (Balanced, High-Recall, High-Precision) on a calibration slice ONLY.
    For Balanced Seasonal mode, enforce min specificity >= 0.35 (or fallback to max balanced accuracy)
    to prevent degenerate 0%-specificity thresholds in high-base-rate Summer."""
    grid = np.arange(0.05, 0.90, 0.005)

    def _bal_thresh(ps, ys):
        # Balanced Accuracy (Youden's J) or constrained F1 with spec >= 0.35
        valid = [t for t in grid if (confusion_matrix(ys, ps >= t, labels=[0, 1]).ravel()[0] / max((ys == 0).sum(), 1)) >= 0.35]
        if valid:
            return float(max(valid, key=lambda t: f1_score(ys, ps >= t, zero_division=0)))
        return float(max(grid, key=lambda t: balanced_accuracy_score(ys, ps >= t)))

    t_glob_bal_unconstrained = float(max(grid, key=lambda t: f1_score(yt, p >= t, zero_division=0)))
    t_glob_bal = _bal_thresh(p, yt)
    t_glob_rec = float(max(grid, key=lambda t: f_beta(yt, p >= t, 2.0)))
    t_glob_prec = float(max(grid, key=lambda t: f_beta(yt, p >= t, 0.5)))

    seas_cfg = {"balanced": {}, "balanced_unconstrained": {}, "high_recall": {}, "high_precision": {}}
    for s in np.unique(seas):
        m = seas == s
        ps, ys = p[m], yt[m]
        seas_cfg["balanced_unconstrained"][s] = float(max(grid, key=lambda t: f1_score(ys, ps >= t, zero_division=0)))
        seas_cfg["balanced"][s] = _bal_thresh(ps, ys)
        seas_cfg["high_recall"][s] = float(max(grid, key=lambda t: f_beta(ys, ps >= t, 2.0)))
        seas_cfg["high_precision"][s] = float(max(grid, key=lambda t: f_beta(ys, ps >= t, 0.5)))

    return {
        "global": {
            "balanced": t_glob_bal,
            "balanced_unconstrained": t_glob_bal_unconstrained,
            "high_recall": t_glob_rec,
            "high_precision": t_glob_prec,
        },
        "seasonal": seas_cfg,
    }


def main():
    d = clean(load())
    orig = d[d.is_synthetic == 0].reset_index(drop=True)
    year = orig.date.dt.year.values
    season = orig.date.dt.month.map(get_season).values

    tr_full = year < 2024   # 2019-2023 (n=9,980)
    te_mask = year == 2024  # 2024 historical benchmark (n=2,020)

    X64 = feats(orig, eng=True, coords=False, drop_state=True)
    y = orig["fire_next_24h"].values

    # Hyperparameters (documented from historical 2020-2023 OOF Optuna searches)
    CAT_V3 = dict(iterations=450, learning_rate=0.017664394760743156, depth=4, l2_leaf_reg=6.587027797781973, random_seed=42, verbose=0)
    CAT_OPT = dict(iterations=700, learning_rate=0.01785285039694065, depth=5, l2_leaf_reg=3.3011878396070498,
                   random_strength=5.09421466947913, subsample=0.673234541256703, rsm=0.8507155288315593, random_seed=42, verbose=0)
    XGB_OPT = dict(n_estimators=400, learning_rate=0.01225199210177624, max_depth=3, min_child_weight=19,
                   subsample=0.6427133821956725, colsample_bytree=0.5475884550556351,
                   reg_alpha=0.1171593739230706, reg_lambda=15.242391728466368, gamma=0.5175599632000338, random_state=42, verbosity=0)
    LGB_OPT = dict(n_estimators=300, learning_rate=0.01225199210177624, max_depth=3, num_leaves=5, min_child_samples=23,
                   subsample=0.7733119185389445, colsample_bytree=0.3171942605576092,
                   reg_alpha=6.586289317583113, reg_lambda=2.171103454376614, random_state=42, verbose=-1)

    base_models = {
        "1_CatBoost_v3": lambda: CatBoostClassifier(**CAT_V3),
        "2_CatBoost_Opt": lambda: CatBoostClassifier(**CAT_OPT),
        "3_XGBoost": lambda: XGBClassifier(**XGB_OPT),
        "4_LightGBM": lambda: LGBMClassifier(**LGB_OPT),
        "5_ExtraTrees": lambda: make_pipeline(SimpleImputer(strategy="median"),
                                              ExtraTreesClassifier(n_estimators=400, max_depth=8, min_samples_leaf=20, max_features=0.4, random_state=42, n_jobs=-1)),
        "6_RandomForest": lambda: make_pipeline(SimpleImputer(strategy="median"),
                                                RandomForestClassifier(n_estimators=400, max_depth=8, min_samples_leaf=20, max_features=0.4, random_state=42, n_jobs=-1)),
        "7_HistGB": lambda: HistGradientBoostingClassifier(max_depth=1, max_iter=300, learning_rate=0.03, l2_regularization=5.0, random_state=42),
        "8_LogReg": lambda: make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                                          LogisticRegression(C=0.05, max_iter=1000)),
    }

    # 1. Chronological expanding-window OOF (2020-2023, n=7,966)
    oof_raw = {}
    oof_mask = np.zeros(len(orig), dtype=bool)
    for name, fn in base_models.items():
        oof = np.zeros(len(orig))
        for v in (2020, 2021, 2022, 2023):
            tr, va = year < v, year == v
            m = fn().fit(X64.iloc[tr], y[tr])
            oof[va] = m.predict_proba(X64.iloc[va])[:, 1]
            oof_mask[va] = True
        oof_raw[name] = oof[oof_mask]

    y_oof = y[oof_mask]
    seas_oof = season[oof_mask]
    year_oof = year[oof_mask]

    # 9. Three-model GBDT ensemble (equal blend of Opt CatBoost, XGBoost, LightGBM)
    gbdt3_keys = ["2_CatBoost_Opt", "3_XGBoost", "4_LightGBM"]
    oof_raw["9_GBDT_3Ensemble"] = np.mean([oof_raw[k] for k in gbdt3_keys], axis=0)

    # 10. Stacking ensemble (cross-fitted LogisticRegression on OOF logits of GBDT3 + HistGB + LogReg)
    stack_keys = ["2_CatBoost_Opt", "3_XGBoost", "4_LightGBM", "7_HistGB", "8_LogReg"]
    P_oof_s = np.column_stack([oof_raw[k] for k in stack_keys])
    logits_oof_s = np.log(np.clip(P_oof_s, 1e-6, 1 - 1e-6) / (1 - np.clip(P_oof_s, 1e-6, 1 - 1e-6)))
    p_stack_oof = np.zeros(len(y_oof))
    kf = KFold(n_splits=4, shuffle=False)
    for tr_i, va_i in kf.split(logits_oof_s):
        meta = LogisticRegression(C=0.1, max_iter=1000).fit(logits_oof_s[tr_i], y_oof[tr_i])
        p_stack_oof[va_i] = meta.predict_proba(logits_oof_s[va_i])[:, 1]
    oof_raw["10_Stacking_Ensemble"] = p_stack_oof

    # 2. Fit all 10 models on 2019-2023 (n=9,980) and predict on 2024 (n=2,020)
    test_raw = {}
    fitted_models = {}
    for name, fn in base_models.items():
        m = fn().fit(X64.iloc[tr_full], y[tr_full])
        fitted_models[name] = m
        test_raw[name] = m.predict_proba(X64.iloc[te_mask])[:, 1]

    test_raw["9_GBDT_3Ensemble"] = np.mean([test_raw[k] for k in gbdt3_keys], axis=0)
    meta_full = LogisticRegression(C=0.1, max_iter=1000).fit(logits_oof_s, y_oof)
    P_te_s = np.column_stack([test_raw[k] for k in stack_keys])
    logits_te_s = np.log(np.clip(P_te_s, 1e-6, 1 - 1e-6) / (1 - np.clip(P_te_s, 1e-6, 1 - 1e-6)))
    test_raw["10_Stacking_Ensemble"] = meta_full.predict_proba(logits_te_s)[:, 1]

    # 3. Platt calibration fitted strictly on 2020-2023 OOF
    oof_cal, test_cal, platt_params = {}, {}, {}
    for name in oof_raw:
        po = np.clip(oof_raw[name], 1e-6, 1 - 1e-6)
        pt = np.clip(test_raw[name], 1e-6, 1 - 1e-6)
        lr = LogisticRegression(C=1e6).fit(np.log(po / (1 - po))[:, None], y_oof)
        oof_cal[name] = lr.predict_proba(np.log(po / (1 - po))[:, None])[:, 1]
        test_cal[name] = lr.predict_proba(np.log(pt / (1 - pt))[:, None])[:, 1]
        platt_params[name] = {"a": float(lr.coef_[0, 0]), "b": float(lr.intercept_[0])}

    # 4. Nested OOF Threshold Evaluation (tune on 3 OOF years, evaluate on 4th OOF year — zero overlap!)
    nested_eval = {}
    for mode_name in ("balanced", "balanced_unconstrained", "high_recall", "high_precision"):
        q_nest_glob = np.zeros(len(y_oof), dtype=bool)
        q_nest_seas = np.zeros(len(y_oof), dtype=bool)
        p_v3_oof = oof_cal["1_CatBoost_v3"]
        for yr in (2020, 2021, 2022, 2023):
            tr_n = year_oof != yr
            va_n = year_oof == yr
            th = select_thresholds_on_slice(p_v3_oof[tr_n], y_oof[tr_n], seas_oof[tr_n])
            q_nest_glob[va_n] = p_v3_oof[va_n] >= th["global"][mode_name]
            q_nest_seas[va_n] = [p_v3_oof[va_n][i] >= th["seasonal"][mode_name][seas_oof[va_n][i]] for i in range(va_n.sum())]
        nested_eval[mode_name] = {
            "global_oof_nested": full_stats(y_oof, q_nest_glob),
            "seasonal_oof_nested": full_stats(y_oof, q_nest_seas),
        }

    # Final thresholds fitted on full 2020-2023 OOF (never touching 2024!)
    final_thresholds_v4 = select_thresholds_on_slice(oof_cal["1_CatBoost_v3"], y_oof, seas_oof)
    (V4_DIR / "threshold_config_v4.json").write_text(json.dumps(final_thresholds_v4, indent=2))

    # 5. Evaluate all 10 models on 2024 + 2,000-resample paired bootstrap vs 1_CatBoost_v3
    y_te = y[te_mask]
    seas_te = season[te_mask]
    p_ref = test_cal["1_CatBoost_v3"]

    def boot_vs_v3(p_cand):
        rng = np.random.default_rng(42)
        n = len(y_te)
        dprs, drocs, dbri = [], [], []
        for _ in range(2000):
            idx = rng.integers(0, n, size=n)
            yt = y_te[idx]
            if yt.sum() == 0 or yt.sum() == n:
                continue
            dprs.append(average_precision_score(yt, p_cand[idx]) - average_precision_score(yt, p_ref[idx]))
            drocs.append(roc_auc_score(yt, p_cand[idx]) - roc_auc_score(yt, p_ref[idx]))
            dbri.append(brier_score_loss(yt, p_cand[idx]) - brier_score_loss(yt, p_ref[idx]))
        return {
            "d_pr": float(average_precision_score(y_te, p_cand) - average_precision_score(y_te, p_ref)),
            "d_pr_ci": [float(np.percentile(dprs, 2.5)), float(np.percentile(dprs, 97.5))],
            "p_pr": float(2 * min(np.mean(np.array(dprs) <= 0), np.mean(np.array(dprs) >= 0))),
            "d_roc": float(roc_auc_score(y_te, p_cand) - roc_auc_score(y_te, p_ref)),
            "d_roc_ci": [float(np.percentile(drocs, 2.5)), float(np.percentile(drocs, 97.5))],
            "p_roc": float(2 * min(np.mean(np.array(drocs) <= 0), np.mean(np.array(drocs) >= 0))),
            "d_brier": float(brier_score_loss(y_te, p_cand) - brier_score_loss(y_te, p_ref)),
            "d_brier_ci": [float(np.percentile(dbri, 2.5)), float(np.percentile(dbri, 97.5))],
            "p_brier": float(2 * min(np.mean(np.array(dbri) <= 0), np.mean(np.array(dbri) >= 0))),
        }

    bench_rows = []
    bench_details = {}
    for name in oof_raw:
        p_o, p_t = oof_cal[name], test_cal[name]
        th_m = select_thresholds_on_slice(p_o, y_oof, seas_oof)
        t_b = th_m["global"]["balanced"]
        st = full_stats(y_te, p_t >= t_b, t_b)
        row = {
            "model": name,
            "oof_roc": round(roc_auc_score(y_oof, p_o), 4),
            "oof_pr": round(average_precision_score(y_oof, p_o), 4),
            "test_roc": round(roc_auc_score(y_te, p_t), 4),
            "test_pr": round(average_precision_score(y_te, p_t), 4),
            "test_brier": round(brier_score_loss(y_te, p_t), 4),
            "test_logloss": round(log_loss(y_te, np.clip(p_t, 1e-6, 1 - 1e-6)), 4),
            "test_ece": round(compute_ece(y_te, p_t), 4),
            **{k: round(v, 4) if isinstance(v, float) else v for k, v in st.items()},
        }
        bench_rows.append(row)
        bench_details[name] = {**row, "bootstrap_vs_v3": None if name == "1_CatBoost_v3" else boot_vs_v3(p_t)}

    # 6. Seasonal & Mode breakdown for CatBoost v4 (retained v3 weights + upgraded thresholds)
    seasonal_modes_2024 = {}
    for scope in ("global", "seasonal"):
        seasonal_modes_2024[scope] = {}
        for mode_name in ("balanced", "balanced_unconstrained", "high_recall", "high_precision"):
            if scope == "global":
                t = final_thresholds_v4["global"][mode_name]
                q = p_ref >= t
                seasonal_modes_2024[scope][mode_name] = full_stats(y_te, q, t)
            else:
                q = np.array([p_ref[i] >= final_thresholds_v4["seasonal"][mode_name][seas_te[i]] for i in range(len(p_ref))])
                res_m = full_stats(y_te, q)
                res_m["per_season"] = {
                    s: {
                        **full_stats(y_te[seas_te == s], p_ref[seas_te == s] >= final_thresholds_v4["seasonal"][mode_name][s],
                                     final_thresholds_v4["seasonal"][mode_name][s]),
                        "roc_auc": float(roc_auc_score(y_te[seas_te == s], p_ref[seas_te == s])),
                        "pr_auc": float(average_precision_score(y_te[seas_te == s], p_ref[seas_te == s])),
                    }
                    for s in np.unique(seas_te)
                }
                seasonal_modes_2024[scope][mode_name] = res_m

    # Save CatBoost v4 model & metadata (preserving v3 files!)
    fitted_models["1_CatBoost_v3"].save_model(str(MOD / "catboost_wildfire_v4.cbm"))
    (MOD / "model_metadata_v4.json").write_text(json.dumps({
        "version": "FIRELINE_v4",
        "model_type": "CatBoostClassifier",
        "model_file": "catboost_wildfire_v4.cbm",
        "features": list(X64.columns),
        "thresholds": final_thresholds_v4,
        "platt": platt_params["1_CatBoost_v3"],
        "params": CAT_V3,
        "trained_on": "original rows 2019-2023 (n=9980, strict no-2024 leakage)",
    }, indent=2))

    out_bundle = {
        "benchmark_table": bench_rows,
        "benchmark_details": bench_details,
        "nested_oof_threshold_eval": nested_eval,
        "seasonal_modes_2024": seasonal_modes_2024,
    }
    (V4_DIR / "benchmark_results_v4.json").write_text(json.dumps(out_bundle, indent=2))
    print(pd.DataFrame(bench_rows).sort_values("test_pr", ascending=False).to_string(index=False))
    print("\n--- Nested OOF Threshold Eval (CatBoost v4, zero overlap) ---")
    print(json.dumps(nested_eval, indent=2))
    print("\n--- 2024 Seasonal Balanced (Constrained Spec >= 0.35 vs Unconstrained) ---")
    print("Constrained:", json.dumps(seasonal_modes_2024["seasonal"]["balanced"], indent=2))


if __name__ == "__main__":
    main()
