"""Stage 6: Feature Engineering for EV Battery Health Prediction.

Creates:
- Past-only rolling statistics & delta trends for non-leaking sensor features
- Rolling temperature averages
- Analytics-only historical capacity features (previous cycle capacity,
  capacity change, rolling average capacity, degradation rate) strictly
  excluded from ML_FEATURES to guarantee zero target leakage.
"""

from __future__ import annotations

from pathlib import Path
import pandas as pd

from src.preprocessing import ROLLING_SOURCE_COLS, get_ml_feature_columns


def run_feature_engineering(
    in_path: Path = Path("data/processed/cleaned_benchmark_cycles.csv"),
    out_path: Path = Path("data/processed/battery_features_engineered.csv"),
    rolling_window: int = 5,
) -> tuple[pd.DataFrame, list[str]]:
    """Build cycle-level, lag, and rolling features with chronological grouping."""
    df = pd.read_csv(in_path)
    df["timestamp_dt"] = pd.to_datetime(df["timestamp"], format="ISO8601")
    df = df.sort_values(["battery_id", "discharge_cycle"]).reset_index(drop=True)

    # Past-only rolling statistics & delta trends for sensor & charging features
    for col in ROLLING_SOURCE_COLS:
        grouped = df.groupby("battery_id")[col]
        df[f"{col}_roll{rolling_window}_mean"] = grouped.transform(
            lambda s: s.rolling(window=rolling_window, min_periods=1).mean()
        )
        df[f"{col}_roll{rolling_window}_std"] = grouped.transform(
            lambda s: s.rolling(window=rolling_window, min_periods=1).std().fillna(0.0)
        )
        lag_val = grouped.transform(lambda s: s.shift(rolling_window - 1).fillna(s.iloc[0]))
        df[f"{col}_delta{rolling_window}"] = df[col] - lag_val

    # Analytics-only capacity & thermal trend columns (excluded from ML_FEATURES)
    df["prev_cycle_capacity_ah"] = df.groupby("battery_id")["capacity_ah"].shift(1)
    df["capacity_change_ah"] = df.groupby("battery_id")["capacity_ah"].diff().fillna(0.0)
    df["rolling_avg_capacity_ah"] = df.groupby("battery_id")["capacity_ah"].transform(
        lambda s: s.rolling(window=rolling_window, min_periods=1).mean()
    )
    df["rolling_temp_avg_c"] = df.groupby("battery_id")["dis_temp_mean"].transform(
        lambda s: s.rolling(window=rolling_window, min_periods=1).mean()
    )
    df["capacity_fade_per_cycle"] = (
        df.groupby("battery_id")["capacity_ah"]
        .transform(lambda s: -s.diff().rolling(window=rolling_window, min_periods=1).mean())
        .fillna(0.0)
    )

    ml_features = get_ml_feature_columns()
    df.to_csv(out_path, index=False)
    return df, ml_features


if __name__ == "__main__":
    feat_df, feat_cols = run_feature_engineering()
    print(f"Engineered dataset shape: {feat_df.shape}")
    print(f"Leak-free ML features: {len(feat_cols)}")
    print("Missing ML values:", int(feat_df[feat_cols].isna().sum().sum()))
