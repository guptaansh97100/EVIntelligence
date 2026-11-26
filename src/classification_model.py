"""Stage 8.3 & 10: Battery Health-State Classification & Model Saving.

Trains Logistic Regression (with StandardScaler), Decision Tree Classifier,
and Random Forest Classifier (median imputer only) to classify cycles into
Healthy (>=80% SOH), Moderate (70-80% SOH), and Critical (<70% SOH).
Saves models/classification_model.pkl and models/classification_preprocessor.pkl.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from src.preprocessing import (
    build_linear_preprocessor,
    build_tree_preprocessor,
    chronological_battery_split,
    get_ml_feature_columns,
)

HEALTH_LABELS = ["Healthy", "Moderate", "Critical"]


def classification_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, Any]:
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision_macro": round(float(precision_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "recall_macro": round(float(recall_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "f1_macro": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "f1_weighted": round(float(f1_score(y_true, y_pred, average="weighted", zero_division=0)), 4),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=[0, 1, 2]).tolist(),
        "report": classification_report(
            y_true, y_pred, labels=[0, 1, 2], target_names=HEALTH_LABELS, output_dict=True, zero_division=0
        ),
    }


def make_classifier_pipelines(features: list[str]) -> dict[str, Pipeline]:
    return {
        "Logistic Regression": Pipeline(
            [
                ("prep", build_linear_preprocessor(features)),
                ("model", LogisticRegression(max_iter=2000, random_state=42)),
            ]
        ),
        "Decision Tree Classifier": Pipeline(
            [
                ("prep", build_tree_preprocessor(features)),
                ("model", DecisionTreeClassifier(max_depth=5, min_samples_leaf=4, random_state=42)),
            ]
        ),
        "Random Forest Classifier": Pipeline(
            [
                ("prep", build_tree_preprocessor(features)),
                ("model", RandomForestClassifier(n_estimators=200, max_depth=8, min_samples_leaf=3, random_state=42)),
            ]
        ),
    }


def train_and_evaluate_classification(
    df: pd.DataFrame,
    models_dir: Path = Path("models"),
) -> dict[str, Any]:
    """Evaluate classification models on Time-Based and LOGO splits and save best pipeline."""
    models_dir.mkdir(parents=True, exist_ok=True)
    features = get_ml_feature_columns()

    tr_mask, te_mask = chronological_battery_split(df, train_frac=0.80)
    time_metrics: dict[str, Any] = {}
    time_preds = df.loc[
        te_mask, ["battery_id", "discharge_cycle", "health_state", "health_risk_code"]
    ].copy()

    for name, pipe in make_classifier_pipelines(features).items():
        pipe.fit(df.loc[tr_mask, features], df.loc[tr_mask, "health_risk_code"])
        pred_train = pipe.predict(df.loc[tr_mask, features])
        pred_test = pipe.predict(df.loc[te_mask, features])
        m = classification_metrics(df.loc[te_mask, "health_risk_code"].to_numpy(), pred_test)
        m["train_accuracy"] = round(float(accuracy_score(df.loc[tr_mask, "health_risk_code"], pred_train)), 4)
        time_metrics[name] = m
        time_preds[f"pred_risk_{name}"] = pred_test

    logo_oof = {name: np.zeros(len(df), dtype=int) for name in make_classifier_pipelines(features)}
    for bid in df["battery_id"].unique():
        tr = df["battery_id"] != bid
        te = df["battery_id"] == bid
        for name, pipe in make_classifier_pipelines(features).items():
            pipe.fit(df.loc[tr, features], df.loc[tr, "health_risk_code"])
            logo_oof[name][te] = pipe.predict(df.loc[te, features])

    logo_metrics = {
        name: classification_metrics(df["health_risk_code"].to_numpy(), preds)
        for name, preds in logo_oof.items()
    }

    best_name = max(logo_metrics, key=lambda k: logo_metrics[k]["f1_macro"])
    final_pipe = make_classifier_pipelines(features)[best_name].fit(df[features], df["health_risk_code"])
    rf_pipe = make_classifier_pipelines(features)["Random Forest Classifier"].fit(df[features], df["health_risk_code"])
    feat_imp = [
        {"feature": f, "importance": round(float(v), 5)}
        for f, v in sorted(zip(features, rf_pipe.named_steps["model"].feature_importances_), key=lambda x: -x[1])
    ]

    joblib.dump(final_pipe.named_steps["model"], models_dir / "classification_model.pkl")
    joblib.dump(final_pipe.named_steps["prep"], models_dir / "classification_preprocessor.pkl")
    joblib.dump({"model": final_pipe, "model_name": best_name, "features": features}, models_dir / "risk_model.joblib")

    return {
        "best_model": best_name,
        "time_based_metrics": time_metrics,
        "logo_metrics": logo_metrics,
        "time_preds": time_preds,
        "logo_oof": logo_oof,
        "feature_importance": feat_imp,
        "model_params": {k: str(v.named_steps["model"].get_params()) for k, v in make_classifier_pipelines(features).items()},
    }
