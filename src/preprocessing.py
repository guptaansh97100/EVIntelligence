"""Stage 4: Preprocessing Pipelines and Validation Splits.

Builds leak-free scikit-learn ColumnTransformer pipelines:
- Linear / Logistic models: SimpleImputer(median) + StandardScaler
- Decision Tree / Random Forest models: SimpleImputer(median) only (no scaling)
Also provides chronological time-based split and Leave-One-Battery-Out splits.
"""

from __future__ import annotations

from typing import Tuple

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

SENSOR_BASE_FEATURES = [
    "chg_duration_s",
    "chg_cc_duration_s",
    "chg_cv_duration_s",
    "chg_cc_ratio",
    "chg_voltage_mean",
    "chg_current_mean",
    "chg_temp_mean",
    "chg_temp_max",
    "chg_temp_rise",
    "dis_voltage_mean",
    "dis_voltage_std",
    "dis_voltage_min",
    "dis_voltage_max",
    "dis_voltage_drop_60s",
    "dis_voltage_slope_300s",
    "dis_current_mean",
    "dis_current_std",
    "dis_temp_mean",
    "dis_temp_std",
    "dis_temp_max",
    "dis_temp_rise",
    "dis_temp_slope_300s",
]

ROLLING_SOURCE_COLS = [
    "chg_cc_ratio",
    "chg_cv_duration_s",
    "dis_voltage_mean",
    "dis_voltage_drop_60s",
    "dis_temp_max",
    "dis_temp_slope_300s",
]

# Explicit leak-excluded columns (targets, future indicators, and coulomb capacity proxies)
FORBIDDEN_LEAKAGE_COLS = {
    "capacity_ah",
    "soh_pct",
    "soh_vs_initial_pct",
    "rul_cycles",
    "eol_cycle",
    "health_state",
    "health_risk_code",
    "dis_duration_s",
    "discharge_cycle",
    "capacity_change_ah",
    "capacity_fade_per_cycle",
    "soh_fade_pct_per_cycle",
    "prev_cycle_capacity_ah",
    "rolling_avg_capacity_ah",
}


def get_ml_feature_columns() -> list[str]:
    """Return the 40 strictly leak-free sensor, lag, and rolling features."""
    cols = list(SENSOR_BASE_FEATURES)
    for c in ROLLING_SOURCE_COLS:
        cols.extend([f"{c}_roll5_mean", f"{c}_roll5_std", f"{c}_delta5"])
    assert not (set(cols) & FORBIDDEN_LEAKAGE_COLS), "Target leakage detected in feature list!"
    return cols


def build_linear_preprocessor(feature_cols: list[str]) -> ColumnTransformer:
    """Preprocessor for Linear/Logistic Regression: median imputer + StandardScaler."""
    num_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    return ColumnTransformer(transformers=[("num", num_pipe, feature_cols)], remainder="drop")


def build_tree_preprocessor(feature_cols: list[str]) -> ColumnTransformer:
    """Preprocessor for Decision Trees & Random Forest: median imputer only (no scaling)."""
    num_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
        ]
    )
    return ColumnTransformer(transformers=[("num", num_pipe, feature_cols)], remainder="drop")


def chronological_battery_split(df: pd.DataFrame, train_frac: float = 0.80) -> Tuple[np.ndarray, np.ndarray]:
    """Split each battery's cycles chronologically (past train -> future test)."""
    train_mask = np.zeros(len(df), dtype=bool)
    for _, grp in df.groupby("battery_id", sort=False):
        cutoff = int(len(grp) * train_frac)
        train_mask[grp.index[:cutoff]] = True
    return train_mask, ~train_mask
