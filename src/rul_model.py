"""Stage 8.2 & 10: RUL Regression Training & Model Saving.

Trains Linear Regression, Decision Tree Regressor, and Random Forest Regressor
strictly on verified EOL-crossing batteries (B0005, B0006, B0018).
Saves models/rul_model.pkl and models/rul_preprocessor.pkl.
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


def rul_regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, Any]:
    mae = float(mean_absolute_error(y_true, y_pred))
    mse = float(mean_squared_error(y_true, y_pred))
    rmse = float(root_mean_squared_error(y_true, y_pred))
    r2 = float(r2_score(y_true, y_pred))
    nz = y_true > 0
    mape = float(np.mean(np.abs((y_true[nz] - y_pred[nz]) / y_true[nz])) * 100.0) if np.any(nz) else None
    return {
        "mae": round(mae, 4),
        "mse": round(mse, 4),
        "rmse": round(rmse, 4),
        "mape_pct": round(mape, 3) if mape is not None else None,
        "r2": round(r2, 4),
    }


def make_rul_pipelines(features: list[str]) -> dict[str, Pipeline]:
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


def train_and_evaluate_rul(
    df: pd.DataFrame,
    models_dir: Path = Path("models"),
) -> dict[str, Any]:
    """Train & evaluate RUL models strictly on complete EOL batteries."""
    models_dir.mkdir(parents=True, exist_ok=True)
    features = get_ml_feature_columns()
    df_rul = df.dropna(subset=["rul_cycles"]).reset_index(drop=True)

    # Chronological 60/40 split so future window contains RUL countdown + post-EOL
    tr_mask, te_mask = chronological_battery_split(df_rul, train_frac=0.60)
    time_metrics: dict[str, Any] = {}
    time_preds = df_rul.loc[
        te_mask, ["battery_id", "discharge_cycle", "capacity_ah", "soh_pct", "rul_cycles"]
    ].copy()

    for name, pipe in make_rul_pipelines(features).items():
        pipe.fit(df_rul.loc[tr_mask, features], df_rul.loc[tr_mask, "rul_cycles"])
        pred_train = pipe.predict(df_rul.loc[tr_mask, features])
        pred_test = np.clip(pipe.predict(df_rul.loc[te_mask, features]), 0.0, None)
        m = rul_regression_metrics(df_rul.loc[te_mask, "rul_cycles"].to_numpy(), pred_test)
        m["train_r2"] = round(float(r2_score(df_rul.loc[tr_mask, "rul_cycles"], pred_train)), 4)
        time_metrics[name] = m
        time_preds[f"pred_rul_{name}"] = pred_test

    # Leave-One-Battery-Out across B0005, B0006, B0018
    logo_oof = {name: np.zeros(len(df_rul)) for name in make_rul_pipelines(features)}
    for bid in df_rul["battery_id"].unique():
        tr = df_rul["battery_id"] != bid
        te = df_rul["battery_id"] == bid
        for name, pipe in make_rul_pipelines(features).items():
            pipe.fit(df_rul.loc[tr, features], df_rul.loc[tr, "rul_cycles"])
            logo_oof[name][te] = np.clip(pipe.predict(df_rul.loc[te, features]), 0.0, None)

    logo_metrics = {
        name: rul_regression_metrics(df_rul["rul_cycles"].to_numpy(), preds)
        for name, preds in logo_oof.items()
    }

    best_name = min(logo_metrics, key=lambda k: logo_metrics[k]["rmse"])
    final_pipe = make_rul_pipelines(features)[best_name].fit(df_rul[features], df_rul["rul_cycles"])
    rf_pipe = make_rul_pipelines(features)["Random Forest Regressor"].fit(df_rul[features], df_rul["rul_cycles"])
    feat_imp = [
        {"feature": f, "importance": round(float(v), 5)}
        for f, v in sorted(zip(features, rf_pipe.named_steps["model"].feature_importances_), key=lambda x: -x[1])
    ]

    joblib.dump(final_pipe.named_steps["model"], models_dir / "rul_model.pkl")
    joblib.dump(final_pipe.named_steps["prep"], models_dir / "rul_preprocessor.pkl")
    joblib.dump({"model": final_pipe, "model_name": best_name, "features": features}, models_dir / "rul_model.joblib")

    return {
        "best_model": best_name,
        "df_rul": df_rul,
        "time_based_metrics": time_metrics,
        "logo_metrics": logo_metrics,
        "time_preds": time_preds,
        "logo_oof": logo_oof,
        "feature_importance": feat_imp,
        "final_pipe": final_pipe,
        "model_params": {k: str(v.named_steps["model"].get_params()) for k, v in make_rul_pipelines(features).items()},
    }
