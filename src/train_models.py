"""Train and evaluate SOH, RUL, and Battery Health-State Risk models.

Implements:
- Regression: Linear Regression, Decision Tree Regressor, Random Forest Regressor
- Classification: Logistic Regression, Decision Tree Classifier, Random Forest Classifier
- Validation:
  1) Time-Based Future Split (first 80% chronological cycles -> last 20% future cycles)
  2) Leave-One-Battery-Out (LOGO) Cross-Validation across batteries
- Strict anti-leakage feature set and genuine out-of-sample evaluation metrics.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    precision_score,
    r2_score,
    recall_score,
    root_mean_squared_error,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from src.feature_engineering import ROLLING_SOURCE_COLS, SENSOR_BASE_FEATURES

HEALTH_LABELS = ["Healthy", "Moderate", "High Risk (Inspection Required)"]


def get_feature_columns() -> list[str]:
    """Return the 40 strictly leak-free sensor & past-only rolling features."""
    feats = list(SENSOR_BASE_FEATURES)
    for col in ROLLING_SOURCE_COLS:
        feats.extend([f"{col}_roll5_mean", f"{col}_roll5_std", f"{col}_delta5"])
    return feats


def _regression_metrics(y_true: np.ndarray, y_pred: np.ndarray, is_rul: bool = False) -> dict[str, float]:
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(root_mean_squared_error(y_true, y_pred))
    r2 = float(r2_score(y_true, y_pred))
    nonzero = np.abs(y_true) > 1e-6
    if np.any(nonzero):
        mape = float(np.mean(np.abs((y_true[nonzero] - y_pred[nonzero]) / y_true[nonzero])) * 100.0)
    else:
        mape = float("nan")
    return {
        "mae": round(mae, 4),
        "rmse": round(rmse, 4),
        "mape_pct": round(mape, 3) if np.isfinite(mape) else None,
        "r2": round(r2, 4),
        "mape_note": "Computed over RUL > 0 cycles" if is_rul else "Standard MAPE (%)",
    }


def _classification_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, Any]:
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision_macro": round(float(precision_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "recall_macro": round(float(recall_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "f1_macro": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "f1_weighted": round(float(f1_score(y_true, y_pred, average="weighted", zero_division=0)), 4),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=[0, 1, 2]).tolist(),
        "report": classification_report(
            y_true,
            y_pred,
            labels=[0, 1, 2],
            target_names=HEALTH_LABELS,
            output_dict=True,
            zero_division=0,
        ),
    }


def _make_regressors() -> dict[str, Any]:
    return {
        "Linear Regression": Pipeline([("scaler", StandardScaler()), ("model", LinearRegression())]),
        "Decision Tree Regressor": DecisionTreeRegressor(max_depth=6, min_samples_leaf=4, random_state=42),
        "Random Forest Regressor": RandomForestRegressor(
            n_estimators=200, max_depth=8, min_samples_leaf=3, random_state=42
        ),
    }


def _make_classifiers() -> dict[str, Any]:
    return {
        "Logistic Regression": Pipeline(
            [("scaler", StandardScaler()), ("model", LogisticRegression(max_iter=2000, random_state=42))]
        ),
        "Decision Tree Classifier": DecisionTreeClassifier(max_depth=5, min_samples_leaf=4, random_state=42),
        "Random Forest Classifier": RandomForestClassifier(
            n_estimators=200, max_depth=8, min_samples_leaf=3, random_state=42
        ),
    }


def _time_split_mask(df: pd.DataFrame, train_frac: float = 0.80) -> np.ndarray:
    mask = np.zeros(len(df), dtype=bool)
    for _, grp in df.groupby("battery_id"):
        cutoff = int(len(grp) * train_frac)
        mask[grp.index[:cutoff]] = True
    return mask


def run_training_pipeline(
    features_path: Path = Path("data/processed/battery_features.csv"),
    models_dir: Path = Path("models"),
    out_dir: Path = Path("data/processed"),
) -> dict[str, Any]:
    """Train all models, run time-based + LOGO validation, and save artifacts."""
    models_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(features_path)
    features = get_feature_columns()

    # =========================================================================
    # 1. TIME-BASED VALIDATION (First 80% chronological cycles -> Last 20%)
    # =========================================================================
    train_mask = _time_split_mask(df, train_frac=0.80)
    test_mask = ~train_mask

    soh_time_metrics: dict[str, Any] = {}
    soh_time_preds = df.loc[test_mask, ["battery_id", "discharge_cycle", "timestamp", "capacity_ah", "soh_pct"]].copy()

    for name, model in _make_regressors().items():
        model.fit(df.loc[train_mask, features], df.loc[train_mask, "soh_pct"])
        pred = np.clip(model.predict(df.loc[test_mask, features]), 0.0, 110.0)
        soh_time_metrics[name] = _regression_metrics(df.loc[test_mask, "soh_pct"].to_numpy(), pred)
        soh_time_preds[f"pred_soh_{name}"] = pred

    # Risk Classification (Time-Based Split)
    risk_time_metrics: dict[str, Any] = {}
    risk_time_preds = df.loc[
        test_mask, ["battery_id", "discharge_cycle", "health_state", "health_risk_code"]
    ].copy()

    for name, model in _make_classifiers().items():
        model.fit(df.loc[train_mask, features], df.loc[train_mask, "health_risk_code"])
        pred = model.predict(df.loc[test_mask, features])
        risk_time_metrics[name] = _classification_metrics(df.loc[test_mask, "health_risk_code"].to_numpy(), pred)
        risk_time_preds[f"pred_risk_{name}"] = pred

    # RUL Regression (Time-Based Split on validated EOL batteries only: B0005, B0006, B0018)
    # Use 60% chronological split so future test window includes pre-EOL countdown (RUL > 0) and post-EOL (RUL = 0)
    df_rul = df.dropna(subset=["rul_cycles"]).reset_index(drop=True)
    rul_train_mask = _time_split_mask(df_rul, train_frac=0.60)
    rul_test_mask = ~rul_train_mask

    rul_time_metrics: dict[str, Any] = {}
    rul_time_preds = df_rul.loc[
        rul_test_mask, ["battery_id", "discharge_cycle", "capacity_ah", "soh_pct", "rul_cycles"]
    ].copy()

    for name, model in _make_regressors().items():
        model.fit(df_rul.loc[rul_train_mask, features], df_rul.loc[rul_train_mask, "rul_cycles"])
        pred = np.clip(model.predict(df_rul.loc[rul_test_mask, features]), 0.0, None)
        rul_time_metrics[name] = _regression_metrics(
            df_rul.loc[rul_test_mask, "rul_cycles"].to_numpy(), pred, is_rul=True
        )
        rul_time_preds[f"pred_rul_{name}"] = pred

    # =========================================================================
    # 2. LEAVE-ONE-BATTERY-OUT (LOGO) VALIDATION (Out-of-sample across cells)
    # =========================================================================
    soh_logo_oof: dict[str, np.ndarray] = {name: np.zeros(len(df)) for name in _make_regressors()}
    risk_logo_oof: dict[str, np.ndarray] = {name: np.zeros(len(df), dtype=int) for name in _make_classifiers()}

    for bid in df["battery_id"].unique():
        tr = df["battery_id"] != bid
        te = df["battery_id"] == bid
        for name, model in _make_regressors().items():
            model.fit(df.loc[tr, features], df.loc[tr, "soh_pct"])
            soh_logo_oof[name][te] = np.clip(model.predict(df.loc[te, features]), 0.0, 110.0)
        for name, model in _make_classifiers().items():
            model.fit(df.loc[tr, features], df.loc[tr, "health_risk_code"])
            risk_logo_oof[name][te] = model.predict(df.loc[te, features])

    soh_logo_metrics = {
        name: _regression_metrics(df["soh_pct"].to_numpy(), preds)
        for name, preds in soh_logo_oof.items()
    }
    risk_logo_metrics = {
        name: _classification_metrics(df["health_risk_code"].to_numpy(), preds)
        for name, preds in risk_logo_oof.items()
    }

    rul_logo_oof: dict[str, np.ndarray] = {name: np.zeros(len(df_rul)) for name in _make_regressors()}
    for bid in df_rul["battery_id"].unique():
        tr = df_rul["battery_id"] != bid
        te = df_rul["battery_id"] == bid
        for name, model in _make_regressors().items():
            model.fit(df_rul.loc[tr, features], df_rul.loc[tr, "rul_cycles"])
            rul_logo_oof[name][te] = np.clip(model.predict(df_rul.loc[te, features]), 0.0, None)

    rul_logo_metrics = {
        name: _regression_metrics(df_rul["rul_cycles"].to_numpy(), preds, is_rul=True)
        for name, preds in rul_logo_oof.items()
    }

    # Save LOGO out-of-sample predictions for full-history visualizations
    logo_df = df[["battery_id", "discharge_cycle", "timestamp", "capacity_ah", "soh_pct", "rul_cycles", "health_state", "health_risk_code"]].copy()
    for name, preds in soh_logo_oof.items():
        logo_df[f"oof_soh_{name}"] = preds
    for name, preds in risk_logo_oof.items():
        logo_df[f"oof_risk_{name}"] = preds

    rul_map = pd.DataFrame({"battery_id": df_rul["battery_id"], "discharge_cycle": df_rul["discharge_cycle"]})
    for name, preds in rul_logo_oof.items():
        rul_map[f"oof_rul_{name}"] = preds
    logo_df = logo_df.merge(rul_map, on=["battery_id", "discharge_cycle"], how="left")

    # =========================================================================
    # 3. FIT FINAL PRODUCTION MODELS (Random Forest selected or best LOGO model)
    # =========================================================================
    best_soh_name = min(soh_logo_metrics, key=lambda k: soh_logo_metrics[k]["rmse"])
    best_rul_name = min(rul_logo_metrics, key=lambda k: rul_logo_metrics[k]["rmse"])
    best_risk_name = max(risk_logo_metrics, key=lambda k: risk_logo_metrics[k]["f1_macro"])

    final_soh = _make_regressors()[best_soh_name].fit(df[features], df["soh_pct"])
    final_rul = _make_regressors()[best_rul_name].fit(df_rul[features], df_rul["rul_cycles"])
    final_risk = _make_classifiers()[best_risk_name].fit(df[features], df["health_risk_code"])

    # Also fit Random Forest models specifically to extract clean feature importances
    rf_soh_imp = _make_regressors()["Random Forest Regressor"].fit(df[features], df["soh_pct"])
    rf_rul_imp = _make_regressors()["Random Forest Regressor"].fit(df_rul[features], df_rul["rul_cycles"])
    rf_risk_imp = _make_classifiers()["Random Forest Classifier"].fit(df[features], df["health_risk_code"])

    feature_importances = {
        "soh": [
            {"feature": f, "importance": round(float(imp), 5)}
            for f, imp in sorted(zip(features, rf_soh_imp.feature_importances_), key=lambda x: -x[1])
        ],
        "rul": [
            {"feature": f, "importance": round(float(imp), 5)}
            for f, imp in sorted(zip(features, rf_rul_imp.feature_importances_), key=lambda x: -x[1])
        ],
        "risk": [
            {"feature": f, "importance": round(float(imp), 5)}
            for f, imp in sorted(zip(features, rf_risk_imp.feature_importances_), key=lambda x: -x[1])
        ],
    }

    # For B0007 (censored for 1.40 Ah EOL), generate predicted RUL using final RUL model
    b7_mask = df["battery_id"] == "B0007"
    logo_df.loc[b7_mask, "pred_rul_censored_b0007"] = np.clip(
        final_rul.predict(df.loc[b7_mask, features]), 0.0, None
    )

    joblib.dump({"model": final_soh, "model_name": best_soh_name, "features": features}, models_dir / "soh_model.joblib")
    joblib.dump({"model": final_rul, "model_name": best_rul_name, "features": features}, models_dir / "rul_model.joblib")
    joblib.dump({"model": final_risk, "model_name": best_risk_name, "features": features}, models_dir / "risk_model.joblib")

    soh_time_preds.to_csv(out_dir / "time_split_soh_predictions.csv", index=False)
    rul_time_preds.to_csv(out_dir / "time_split_rul_predictions.csv", index=False)
    risk_time_preds.to_csv(out_dir / "time_split_risk_predictions.csv", index=False)
    logo_df.to_csv(out_dir / "logo_oof_predictions.csv", index=False)

    summary = {
        "dataset_summary": {
            "total_discharge_cycles": int(len(df)),
            "batteries": sorted(df["battery_id"].unique().tolist()),
            "rul_batteries": sorted(df_rul["battery_id"].unique().tolist()),
            "eol_threshold_ah": 1.40,
            "nominal_capacity_ah": 2.0,
            "feature_count": len(features),
            "features": features,
            "health_labels": HEALTH_LABELS,
        },
        "best_models": {
            "soh": best_soh_name,
            "rul": best_rul_name,
            "risk": best_risk_name,
        },
        "time_based_validation": {
            "description": "Chronological split: first 80% cycles -> last 20% for SOH & Risk; first 60% -> last 40% for RUL",
            "soh_train_rows": int(train_mask.sum()),
            "soh_test_rows": int(test_mask.sum()),
            "rul_train_rows": int(rul_train_mask.sum()),
            "rul_test_rows": int(rul_test_mask.sum()),
            "soh": soh_time_metrics,
            "rul": rul_time_metrics,
            "risk": risk_time_metrics,
        },
        "logo_validation": {
            "description": "Leave-One-Battery-Out cross-validation across unseen battery cells",
            "soh": soh_logo_metrics,
            "rul": rul_logo_metrics,
            "risk": risk_logo_metrics,
        },
        "feature_importances": feature_importances,
    }

    with open(models_dir / "model_metrics.json", "w", encoding="utf-8") as fp:
        json.dump(summary, fp, indent=2)

    return summary


if __name__ == "__main__":
    results = run_training_pipeline()
    print("=== Best Models (by LOGO out-of-sample validation) ===")
    print(results["best_models"])
    print("\n--- SOH (Time-Based 80/20) ---")
    for k, v in results["time_based_validation"]["soh"].items():
        print(f"  {k:26s}: {v}")
    print("\n--- SOH (Leave-One-Battery-Out) ---")
    for k, v in results["logo_validation"]["soh"].items():
        print(f"  {k:26s}: {v}")
    print("\n--- RUL (Time-Based 80/20) ---")
    for k, v in results["time_based_validation"]["rul"].items():
        print(f"  {k:26s}: {v}")
    print("\n--- RUL (Leave-One-Battery-Out) ---")
    for k, v in results["logo_validation"]["rul"].items():
        print(f"  {k:26s}: {v}")
    print("\n--- Risk Classification (Time-Based 80/20) ---")
    for k, v in results["time_based_validation"]["risk"].items():
        print(f"  {k:26s}: Acc={v['accuracy']} P={v['precision_macro']} R={v['recall_macro']} F1={v['f1_macro']}")
    print("\n--- Risk Classification (Leave-One-Battery-Out) ---")
    for k, v in results["logo_validation"]["risk"].items():
        print(f"  {k:26s}: Acc={v['accuracy']} P={v['precision_macro']} R={v['recall_macro']} F1={v['f1_macro']}")
