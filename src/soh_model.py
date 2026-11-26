"""Stage 8.1 & 10: SOH Regression Training & Model Saving.

Trains Linear Regression (with StandardScaler), Decision Tree Regressor,
and Random Forest Regressor (median imputer only, no scaling) on leak-free
sensor & charging features. Evaluates Time-Based (80/20) and LOGO splits,
and saves models/soh_model.pkl + models/soh_preprocessor.pkl.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, root_mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeRegressor

from src.preprocessing import (
    build_linear_preprocessor,
    build_tree_preprocessor,
    chronological_battery_split,
    get_ml_feature_columns,
)


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, Any]:
    mae = float(mean_absolute_error(y_true, y_pred))
    mse = float(mean_squared_error(y_true, y_pred))
    rmse = float(root_mean_squared_error(y_true, y_pred))
    r2 = float(r2_score(y_true, y_pred))
    nz = np.abs(y_true) > 1e-6
    mape = float(np.mean(np.abs((y_true[nz] - y_pred[nz]) / y_true[nz])) * 100.0) if np.any(nz) else None
    return {
        "mae": round(mae, 4),
        "mse": round(mse, 4),
        "rmse": round(rmse, 4),
        "mape_pct": round(mape, 3) if mape is not None else None,
        "r2": round(r2, 4),
    }


def make_soh_pipelines(features: list[str]) -> dict[str, Pipeline]:
    return {
        "Linear Regression": Pipeline(
            [("prep", build_linear_preprocessor(features)), ("model", LinearRegression())]
        ),
        "Decision Tree Regressor": Pipeline(
            [
                ("prep", build_tree_preprocessor(features)),
                ("model", DecisionTreeRegressor(max_depth=6, min_samples_leaf=4, random_state=42)),
            ]
        ),
        "Random Forest Regressor": Pipeline(
            [
                ("prep", build_tree_preprocessor(features)),
                ("model", RandomForestRegressor(n_estimators=200, max_depth=8, min_samples_leaf=3, random_state=42)),
            ]
        ),
    }


def train_and_evaluate_soh(
    df: pd.DataFrame,
    models_dir: Path = Path("models"),
) -> dict[str, Any]:
    """Evaluate SOH models on Time-Based and LOGO splits and save best pipeline."""
    models_dir.mkdir(parents=True, exist_ok=True)
    features = get_ml_feature_columns()

    # 1. Time-Based 80/20 Split
    tr_mask, te_mask = chronological_battery_split(df, train_frac=0.80)
    time_metrics: dict[str, Any] = {}
    time_preds = df.loc[te_mask, ["battery_id", "discharge_cycle", "timestamp", "capacity_ah", "soh_pct"]].copy()

    for name, pipe in make_soh_pipelines(features).items():
        pipe.fit(df.loc[tr_mask, features], df.loc[tr_mask, "soh_pct"])
        pred_train = pipe.predict(df.loc[tr_mask, features])
        pred_test = np.clip(pipe.predict(df.loc[te_mask, features]), 0.0, 110.0)
        m = regression_metrics(df.loc[te_mask, "soh_pct"].to_numpy(), pred_test)
        m["train_r2"] = round(float(r2_score(df.loc[tr_mask, "soh_pct"], pred_train)), 4)
        time_metrics[name] = m
        time_preds[f"pred_soh_{name}"] = pred_test

    # 2. Leave-One-Battery-Out (LOGO)
    logo_oof = {name: np.zeros(len(df)) for name in make_soh_pipelines(features)}
    for bid in df["battery_id"].unique():
        tr = df["battery_id"] != bid
        te = df["battery_id"] == bid
        for name, pipe in make_soh_pipelines(features).items():
            pipe.fit(df.loc[tr, features], df.loc[tr, "soh_pct"])
            logo_oof[name][te] = np.clip(pipe.predict(df.loc[te, features]), 0.0, 110.0)

    logo_metrics = {
        name: regression_metrics(df["soh_pct"].to_numpy(), preds) for name, preds in logo_oof.items()
    }

    best_name = min(logo_metrics, key=lambda k: logo_metrics[k]["rmse"])
    final_pipe = make_soh_pipelines(features)[best_name].fit(df[features], df["soh_pct"])
    rf_pipe = make_soh_pipelines(features)["Random Forest Regressor"].fit(df[features], df["soh_pct"])
    feat_imp = [
        {"feature": f, "importance": round(float(v), 5)}
        for f, v in sorted(zip(features, rf_pipe.named_steps["model"].feature_importances_), key=lambda x: -x[1])
    ]

    # Save model + preprocessor separately (Part 11) and bundled joblib for convenience
    joblib.dump(final_pipe.named_steps["model"], models_dir / "soh_model.pkl")
    joblib.dump(final_pipe.named_steps["prep"], models_dir / "soh_preprocessor.pkl")
    joblib.dump({"model": final_pipe, "model_name": best_name, "features": features}, models_dir / "soh_model.joblib")

    return {
        "best_model": best_name,
        "time_based_metrics": time_metrics,
        "logo_metrics": logo_metrics,
        "time_preds": time_preds,
        "logo_oof": logo_oof,
        "feature_importance": feat_imp,
        "model_params": {k: str(v.named_steps["model"].get_params()) for k, v in make_soh_pipelines(features).items()},
    }
