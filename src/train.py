from __future__ import annotations

import argparse
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error, mean_squared_error

from features import FreightFeaturePipeline

DROP_COLS = ["load_id", "date", "date_dt", "posted_rate", "rpm", "weight"]


def evaluate(y_true: pd.Series, y_pred: np.ndarray, label: str) -> None:
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))
    mape = float(mean_absolute_percentage_error(y_true, y_pred) * 100.0)
    print(f"{label:<36} | RMSE: {rmse:7.2f} | MAE: {mae:6.2f} | MAPE: {mape:5.2f}%")


def run_pipeline(data_dir: Path, out_dir: Path) -> None:
    train_df = pd.read_csv(data_dir / "train-test.csv")
    val_df = pd.read_csv(data_dir / "validation.csv")
    dec_df = pd.read_csv(data_dir / "december-chart-inputs.csv")
    template_df = pd.read_csv(data_dir / "validation-predictions-template.csv")

    # 1. Temporal Validation Split (Train: Jan-Aug 2025 | Val: Sep-Oct 2025)
    train_df["date_dt"] = pd.to_datetime(train_df["date"])
    tr_split = train_df[train_df["date_dt"] < "2025-09-01"].reset_index(drop=True)
    va_split = train_df[train_df["date_dt"] >= "2025-09-01"].reset_index(drop=True)

    cv_pipe = FreightFeaturePipeline(neg_weight_mode="abs").fit(tr_split, va_split)
    X_tr = cv_pipe.transform(tr_split)
    X_va = cv_pipe.transform(va_split)
    feature_cols = [c for c in X_tr.columns if c not in DROP_COLS]
    y_tr = tr_split["posted_rate"]
    y_va = va_split["posted_rate"]

    lgb_cv = lgb.LGBMRegressor(
        objective="huber", alpha=250.0, n_estimators=2500, learning_rate=0.025,
        num_leaves=63, colsample_bytree=0.85, subsample=0.85, subsample_freq=1,
        random_state=42, verbose=-1
    )
    lgb_cv.fit(
        X_tr[feature_cols], y_tr,
        eval_set=[(X_va[feature_cols], y_va)],
        callbacks=[lgb.early_stopping(75, verbose=False)],
    )
    pred_lgb_va = np.maximum(lgb_cv.predict(X_va[feature_cols]), 1.0)
    evaluate(y_va, pred_lgb_va, f"CV LightGBM Huber (iter={lgb_cv.best_iteration_})")

    xgb_cv = xgb.XGBRegressor(
        objective="reg:pseudohubererror", huber_slope=250.0, base_score=float(y_tr.median()),
        n_estimators=2500, learning_rate=0.03, max_depth=6,
        colsample_bytree=0.85, subsample=0.85, min_child_weight=20,
        enable_categorical=True, tree_method="hist", early_stopping_rounds=75, random_state=42
    )
    xgb_cv.fit(X_tr[feature_cols], y_tr, eval_set=[(X_va[feature_cols], y_va)], verbose=False)
    pred_xgb_va = np.maximum(xgb_cv.predict(X_va[feature_cols]), 1.0)
    evaluate(y_va, pred_xgb_va, f"CV XGBoost Huber (iter={xgb_cv.best_iteration_})")

    evaluate(y_va, 0.70 * pred_lgb_va + 0.30 * pred_xgb_va, "CV Ensemble Blend (70% LGBM / 30% XGB)")

    # 2. Retrain multi-seed ensemble on 100% of labeled train-test.csv (48,000 rows)
    full_pipe = FreightFeaturePipeline(neg_weight_mode="abs").fit(train_df, val_df)
    X_train_full = full_pipe.transform(train_df)
    X_val_full = full_pipe.transform(val_df)
    X_dec_full = full_pipe.transform(dec_df)
    y_full = train_df["posted_rate"]

    lgb_iters = int(lgb_cv.best_iteration_ * 1.10)
    xgb_iters = int(xgb_cv.best_iteration_ * 1.10)

    val_lgb = np.zeros(len(val_df))
    dec_lgb = np.zeros(len(dec_df))
    for seed in [42, 1024, 2025]:
        m = lgb.LGBMRegressor(
            objective="huber", alpha=250.0, n_estimators=lgb_iters, learning_rate=0.025,
            num_leaves=63, colsample_bytree=0.85, subsample=0.85, subsample_freq=1,
            random_state=seed, verbose=-1
        )
        m.fit(X_train_full[feature_cols], y_full)
        val_lgb += np.maximum(m.predict(X_val_full[feature_cols]), 1.0) / 3.0
        dec_lgb += np.maximum(m.predict(X_dec_full[feature_cols]), 1.0) / 3.0

    val_xgb = np.zeros(len(val_df))
    dec_xgb = np.zeros(len(dec_df))
    for seed in [42, 2025]:
        m = xgb.XGBRegressor(
            objective="reg:pseudohubererror", huber_slope=250.0, base_score=float(y_full.median()),
            n_estimators=xgb_iters, learning_rate=0.03, max_depth=6,
            colsample_bytree=0.85, subsample=0.85, min_child_weight=20,
            enable_categorical=True, tree_method="hist", random_state=seed
        )
        m.fit(X_train_full[feature_cols], y_full)
        val_xgb += np.maximum(m.predict(X_val_full[feature_cols]), 1.0) / 2.0
        dec_xgb += np.maximum(m.predict(X_dec_full[feature_cols]), 1.0) / 2.0

    final_val = np.round(0.70 * val_lgb + 0.30 * val_xgb, 2)
    final_dec = np.round(0.70 * dec_lgb + 0.30 * dec_xgb, 2)

    out_dir.mkdir(parents=True, exist_ok=True)
    sub = template_df[["load_id"]].merge(
        pd.DataFrame({"load_id": val_df["load_id"], "predicted_rate": final_val}),
        on="load_id", how="left"
    )
    sub.to_csv(out_dir / "validation_predictions.csv", index=False)

    dec_out = dec_df.copy()
    dec_out["predicted_rate"] = final_dec
    dec_out.to_csv(out_dir / "december_chart_inputs_filled.csv", index=False)
    print(f"Saved validation_predictions.csv and december_chart_inputs_filled.csv to {out_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Freight Rate Prediction Model")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--out-dir", type=Path, default=Path("."))
    args = parser.parse_args()
    run_pipeline(args.data_dir, args.out_dir)
