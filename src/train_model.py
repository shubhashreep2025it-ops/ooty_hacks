"""FIRELINE v4: Reproducible training, OOF calibration, 3-mode threshold optimisation,
and strict 2024 holdout evaluation (zero 2024 leakage; preserves all v3 artifacts)."""
import json
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    roc_auc_score, average_precision_score, log_loss, brier_score_loss,
    accuracy_score, precision_score, recall_score, f1_score, balanced_accuracy_score,
    confusion_matrix
)
from pipeline import ROOT, clean, feats, get_season, load

REP, MOD = ROOT / "reports", ROOT / "models"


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


def stats_at_mask(yt: np.ndarray, q: np.ndarray, t: float | None = None) -> dict:
    tn, fp, fn, tp = confusion_matrix(yt, q, labels=[0, 1]).ravel()
    out = {
        "accuracy": float(accuracy_score(yt, q)),
        "balanced_accuracy": float(balanced_accuracy_score(yt, q)),
        "precision": float(precision_score(yt, q, zero_division=0)),
        "recall": float(recall_score(yt, q, zero_division=0)),
        "f1": float(f1_score(yt, q, zero_division=0)),
        "specificity": float(tn / max(tn + fp, 1)),
        "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
    }
    if t is not None:
        out["threshold"] = round(float(t), 4)
    return out


def main():
    d = clean(load())
    orig = d[d.is_synthetic == 0].reset_index(drop=True)
    year = orig.date.dt.year.values
    season = orig.date.dt.month.map(get_season).values

    tr_full = year < 2024   # 2019-2023 (n=9,980)
    te_mask = year == 2024  # 2024 holdout (n=2,020)

    X_tr_all = feats(orig[tr_full], eng=True, coords=False, drop_state=True)
    X_te_all = feats(orig[te_mask], eng=True, coords=False, drop_state=True).reindex(columns=X_tr_all.columns, fill_value=0)
    y_tr_all = orig.loc[tr_full, "fire_next_24h"].values
    y_te = orig.loc[te_mask, "fire_next_24h"].values
    year_tr = year[tr_full]
    seas_tr = season[tr_full]
    seas_te = season[te_mask]

    # Selected CatBoost v4 parameters (retained v3 architecture after 10-model benchmark & paired bootstrap)
    CAT_PARAMS = dict(
        iterations=450,
        learning_rate=0.017664394760743156,
        depth=4,
        l2_leaf_reg=6.587027797781973,
        random_seed=42,
        verbose=0,
    )
    mk_cat = lambda: CatBoostClassifier(**CAT_PARAMS)

    # 1. Chronological expanding-window OOF (2020-2023)
    oof = np.zeros(len(y_tr_all))
    oof_mask = np.zeros(len(y_tr_all), dtype=bool)
    for v in (2020, 2021, 2022, 2023):
        tr, va = year_tr < v, year_tr == v
        oof[va] = mk_cat().fit(X_tr_all.iloc[tr], y_tr_all[tr]).predict_proba(X_tr_all.iloc[va])[:, 1]
        oof_mask[va] = True

    # 2. Platt calibration strictly on 2020-2023 OOF
    oof_c = np.clip(oof[oof_mask], 1e-6, 1 - 1e-6)
    platt = LogisticRegression(C=1e6).fit(np.log(oof_c / (1.0 - oof_c))[:, None], y_tr_all[oof_mask])
    a, b = float(platt.coef_[0, 0]), float(platt.intercept_[0])
    pc_oof = apply_platt(oof[oof_mask], a, b)
    y_oof = y_tr_all[oof_mask]
    s_oof = seas_tr[oof_mask]

    # Save OOF predictions
    oof_df = orig.loc[tr_full].iloc[oof_mask][["record_id", "date", "state", "fire_next_24h"]].copy()
    oof_df["season"] = s_oof
    oof_df["prob_raw"] = oof[oof_mask]
    oof_df["prob_calibrated"] = pc_oof
    oof_df.to_csv(REP / "v4_oof_predictions.csv", index=False)

    # 3. Three operating modes (Global & Seasonal) from OOF only
    grid = np.arange(0.05, 0.90, 0.005)
    mode_betas = {"balanced": 1.0, "high_recall": 2.0, "high_precision": 0.5}
    global_modes = {
        mname: float(max(grid, key=lambda t: f_beta(y_oof, pc_oof >= t, beta)))
        for mname, beta in mode_betas.items()
    }
    seasonal_modes = {
        mname: {
            s: float(max(grid, key=lambda t: f_beta(y_oof[s_oof == s], pc_oof[s_oof == s] >= t, beta)))
            for s in np.unique(s_oof)
        }
        for mname, beta in mode_betas.items()
    }
    thresholds_cfg = {"global": global_modes, "seasonal": seasonal_modes}
    (REP / "v4_threshold_config.json").write_text(json.dumps(thresholds_cfg, indent=2))

    # 4. Fit final CatBoost v4 strictly on 2019-2023 original rows
    final = mk_cat().fit(X_tr_all, y_tr_all)
    final.save_model(str(MOD / "catboost_wildfire_v4.cbm"))

    # Feature importance
    imp = pd.DataFrame({
        "feature": X_tr_all.columns,
        "importance": final.get_feature_importance(),
    }).sort_values("importance", ascending=False)
    imp.to_csv(REP / "v4_feature_importance.csv", index=False)

    # 5. Evaluate once on untouched 2024 holdout
    p_te_raw = final.predict_proba(X_te_all)[:, 1]
    p_te = apply_platt(p_te_raw, a, b)

    eval_modes = {}
    for scope in ("global", "seasonal"):
        eval_modes[scope] = {}
        for mname in mode_betas:
            if scope == "global":
                t = global_modes[mname]
                q = p_te >= t
                eval_modes[scope][mname] = stats_at_mask(y_te, q, t)
            else:
                q = np.array([p_te[i] >= seasonal_modes[mname][seas_te[i]] for i in range(len(p_te))])
                res_m = stats_at_mask(y_te, q)
                res_m["per_season"] = {
                    s: stats_at_mask(y_te[seas_te == s], p_te[seas_te == s] >= seasonal_modes[mname][s], seasonal_modes[mname][s])
                    for s in np.unique(seas_te)
                }
                eval_modes[scope][mname] = res_m

    cal_info = {
        "method": "Platt Scaling (fitted on 2020-2023 OOF logits)",
        "platt_a": a,
        "platt_b": b,
        "oof_brier": float(brier_score_loss(y_oof, pc_oof)),
        "oof_ece": compute_ece(y_oof, pc_oof),
        "test_2024_brier": float(brier_score_loss(y_te, p_te)),
        "test_2024_ece": compute_ece(y_te, p_te),
    }
    (REP / "v4_calibration_info.json").write_text(json.dumps(cal_info, indent=2))

    res = {
        "model": "CatBoost_v4",
        "rows": {"train_2019_2023": int(len(y_tr_all)), "oof_2020_2023": int(len(y_oof)), "test_2024": int(len(y_te))},
        "oof_roc_auc": float(roc_auc_score(y_oof, pc_oof)),
        "oof_pr_auc": float(average_precision_score(y_oof, pc_oof)),
        "test_2024": {
            "fire_rate": float(y_te.mean()),
            "roc_auc": float(roc_auc_score(y_te, p_te)),
            "pr_auc": float(average_precision_score(y_te, p_te)),
            "log_loss": float(log_loss(y_te, np.clip(p_te, 1e-6, 1 - 1e-6))),
            "brier": float(brier_score_loss(y_te, p_te)),
            "ece": compute_ece(y_te, p_te),
            "modes": eval_modes,
        },
    }
    (REP / "v4_test_results.json").write_text(json.dumps(res, indent=2))

    exp_cfg = {
        "version": "FIRELINE_v4",
        "data_source": "dataset/original_expanded_32000.xlsx (is_synthetic == 0 only)",
        "train_years": "2019-2023",
        "oof_years": "2020-2023",
        "holdout_year": 2024,
        "n_features": int(X_tr_all.shape[1]),
        "drop_state": True,
        "params": CAT_PARAMS,
    }
    (REP / "v4_experiment_config.json").write_text(json.dumps(exp_cfg, indent=2))

    (MOD / "model_metadata_v4.json").write_text(json.dumps({
        "version": "FIRELINE_v4",
        "model_type": "CatBoostClassifier",
        "model_file": "catboost_wildfire_v4.cbm",
        "features": list(X_tr_all.columns),
        "thresholds": thresholds_cfg,
        "platt": {"a": a, "b": b},
        "params": CAT_PARAMS,
        "trained_on": "original rows 2019-2023 (n=9980, strict no-2024 leakage)",
    }, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
