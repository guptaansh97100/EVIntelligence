"""Stage 5: Exploratory Data Analysis (EDA) & Figure Generation.

Generates all 12 required EDA charts in reports/figures/ using Matplotlib and
Seaborn, and computes comprehensive descriptive statistics (mean, median, mode,
min, max, std, variance, quartiles, 95th percentile, correlations).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

FIG_DIR = Path("reports/figures")
SNS_STYLE = "whitegrid"


def compute_descriptive_stats(df: pd.DataFrame) -> dict[str, dict[str, float]]:
    """Compute mean, median, mode, min, max, std, var, quartiles, p95."""
    cols = [
        "capacity_ah",
        "soh_pct",
        "dis_voltage_mean",
        "dis_current_mean",
        "dis_temp_mean",
        "dis_temp_max",
        "chg_duration_s",
        "chg_cc_duration_s",
        "chg_cv_duration_s",
    ]
    out: dict[str, dict[str, float]] = {}
    for col in cols:
        s = df[col].dropna()
        mode_val = float(s.mode().iloc[0]) if not s.mode().empty else float("nan")
        out[col] = {
            "mean": round(float(s.mean()), 4),
            "median": round(float(s.median()), 4),
            "mode": round(mode_val, 4),
            "min": round(float(s.min()), 4),
            "max": round(float(s.max()), 4),
            "std": round(float(s.std()), 4),
            "variance": round(float(s.var()), 4),
            "q25": round(float(s.quantile(0.25)), 4),
            "q50": round(float(s.quantile(0.50)), 4),
            "q75": round(float(s.quantile(0.75)), 4),
            "p95": round(float(s.quantile(0.95)), 4),
        }
    return out


def generate_eda_figures(
    modeling_path: Path = Path("data/processed/battery_modeling_dataset.csv"),
    all_ops_path: Path = Path("data/processed/cleaned_all_operations.csv"),
    fig_dir: Path = FIG_DIR,
) -> dict[str, Any]:
    """Generate and save all 12 EDA plots plus summary stats JSON."""
    fig_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style=SNS_STYLE)

    df = pd.read_csv(modeling_path)
    all_ops = pd.read_csv(all_ops_path)

    # 1. Capacity Distribution
    fig, ax = plt.subplots(figsize=(8, 4.8))
    sns.histplot(df["capacity_ah"], bins=28, kde=True, color="#2563eb", ax=ax)
    ax.axvline(1.40, color="#dc2626", linestyle="--", linewidth=1.8, label="EOL Threshold (1.40 Ah)")
    ax.set_title("1. Battery Discharge Capacity Distribution (B0005, B0006, B0007, B0018)")
    ax.set_xlabel("Capacity (Ah)")
    ax.set_ylabel("Cycle Count")
    ax.legend()
    fig.tight_layout()
    fig.savefig(fig_dir / "01_capacity_distribution.png", dpi=150)
    plt.close(fig)

    # 2. Voltage Distribution
    fig, ax = plt.subplots(figsize=(8, 4.8))
    sns.boxplot(data=df, x="battery_id", y="dis_voltage_mean", palette="Set2", hue="battery_id", legend=False, ax=ax)
    ax.set_title("2. Mean Discharge Terminal Voltage Distribution by Battery")
    ax.set_xlabel("Battery ID")
    ax.set_ylabel("Mean Discharge Voltage (V)")
    fig.tight_layout()
    fig.savefig(fig_dir / "02_voltage_distribution.png", dpi=150)
    plt.close(fig)

    # 3. Current Distribution
    fig, ax = plt.subplots(figsize=(8, 4.8))
    sns.histplot(df["dis_current_mean"], bins=24, kde=True, color="#0d9488", ax=ax)
    ax.set_title("3. Mean Discharge Current Distribution (2A Constant Current Protocol)")
    ax.set_xlabel("Mean Discharge Current (A)")
    ax.set_ylabel("Cycle Count")
    fig.tight_layout()
    fig.savefig(fig_dir / "03_current_distribution.png", dpi=150)
    plt.close(fig)

    # 4. Temperature Distribution
    fig, ax = plt.subplots(figsize=(8, 4.8))
    sns.boxplot(data=df, x="battery_id", y="dis_temp_max", palette="YlOrRd", hue="battery_id", legend=False, ax=ax)
    ax.set_title("4. Peak Discharge Surface Temperature Distribution by Battery")
    ax.set_xlabel("Battery ID")
    ax.set_ylabel("Peak Temperature (°C)")
    fig.tight_layout()
    fig.savefig(fig_dir / "04_temperature_distribution.png", dpi=150)
    plt.close(fig)

    # 5. Capacity vs Discharge Cycle (overall scatter + trend)
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    sns.scatterplot(data=df, x="discharge_cycle", y="capacity_ah", hue="battery_id", alpha=0.75, s=35, ax=ax)
    ax.axhline(1.40, color="#dc2626", linestyle="--", linewidth=1.6, label="EOL (1.40 Ah)")
    ax.set_title("5. Measured Capacity vs Sequential Discharge Cycle")
    ax.set_xlabel("Discharge Cycle Number")
    ax.set_ylabel("Capacity (Ah)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(fig_dir / "05_capacity_vs_discharge_cycle.png", dpi=150)
    plt.close(fig)

    # 6. Battery-wise Capacity Degradation Curves
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    sns.lineplot(data=df, x="discharge_cycle", y="capacity_ah", hue="battery_id", linewidth=2.0, ax=ax)
    ax.axhline(1.40, color="#dc2626", linestyle="--", linewidth=1.6, label="1.40 Ah EOL (70% SOH)")
    ax.axhline(1.60, color="#d97706", linestyle=":", linewidth=1.5, label="1.60 Ah Moderate (80% SOH)")
    ax.set_title("6. Battery-Wise Capacity Degradation Trajectories")
    ax.set_xlabel("Discharge Cycle")
    ax.set_ylabel("Capacity (Ah)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(fig_dir / "06_battery_wise_capacity_degradation.png", dpi=150)
    plt.close(fig)

    # 7. SOH Distribution
    fig, ax = plt.subplots(figsize=(8, 4.8))
    sns.histplot(data=df, x="soh_pct", hue="health_state", bins=25, multiple="stack",
                 palette={"Healthy": "#16a34a", "Moderate": "#d97706", "Critical": "#dc2626"}, ax=ax)
    ax.axvline(70.0, color="#dc2626", linestyle="--", linewidth=1.5)
    ax.axvline(80.0, color="#d97706", linestyle=":", linewidth=1.5)
    ax.set_title("7. State of Health (SOH %) Distribution by Health-State Class")
    ax.set_xlabel("State of Health (%)")
    ax.set_ylabel("Cycle Count")
    fig.tight_layout()
    fig.savefig(fig_dir / "07_soh_distribution.png", dpi=150)
    plt.close(fig)

    # 8. Charging Behaviour (CC vs CV Duration Trend over Cycles)
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    df_melted = df.melt(
        id_vars=["battery_id", "discharge_cycle"],
        value_vars=["chg_cc_duration_s", "chg_cv_duration_s"],
        var_name="Phase",
        value_name="Duration (s)",
    )
    df_melted["Phase"] = df_melted["Phase"].map(
        {"chg_cc_duration_s": "CC Phase Duration (s)", "chg_cv_duration_s": "CV Phase Duration (s)"}
    )
    sns.lineplot(data=df_melted, x="discharge_cycle", y="Duration (s)", hue="Phase", errorbar="sd", ax=ax)
    ax.set_title("8. Charging Behaviour Over Aging: CC Phase Shrinks While CV Phase Grows")
    ax.set_xlabel("Cycle Number")
    ax.set_ylabel("Charging Phase Duration (seconds)")
    fig.tight_layout()
    fig.savefig(fig_dir / "08_charging_behaviour.png", dpi=150)
    plt.close(fig)

    # 9. CC Charging Duration vs Capacity
    fig, ax = plt.subplots(figsize=(8, 4.8))
    sns.scatterplot(data=df, x="chg_cc_duration_s", y="capacity_ah", hue="battery_id", alpha=0.75, ax=ax)
    ax.set_title("9. Constant-Current (CC) Charging Duration vs Discharge Capacity")
    ax.set_xlabel("CC Charging Duration (seconds)")
    ax.set_ylabel("Capacity (Ah)")
    fig.tight_layout()
    fig.savefig(fig_dir / "09_cc_duration_vs_capacity.png", dpi=150)
    plt.close(fig)

    # 10. CV Charging Duration vs Capacity
    fig, ax = plt.subplots(figsize=(8, 4.8))
    sns.scatterplot(data=df, x="chg_cv_duration_s", y="capacity_ah", hue="battery_id", alpha=0.75, ax=ax)
    ax.set_title("10. Constant-Voltage (CV) Charging Duration vs Discharge Capacity")
    ax.set_xlabel("CV Charging Duration (seconds)")
    ax.set_ylabel("Capacity (Ah)")
    fig.tight_layout()
    fig.savefig(fig_dir / "10_cv_duration_vs_capacity.png", dpi=150)
    plt.close(fig)

    # 11. Correlation Heatmap
    corr_cols = [
        "capacity_ah",
        "soh_pct",
        "dis_voltage_mean",
        "dis_voltage_drop_60s",
        "dis_voltage_slope_300s",
        "dis_temp_mean",
        "dis_temp_max",
        "dis_temp_rise",
        "chg_cc_duration_s",
        "chg_cv_duration_s",
        "chg_cc_ratio",
        "chg_current_mean",
    ]
    corr_mat = df[corr_cols].corr()
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(corr_mat, annot=True, fmt=".2f", cmap="coolwarm", center=0, square=True, ax=ax)
    ax.set_title("11. Correlation Heatmap of Battery Capacity, SOH & Sensor Features")
    fig.tight_layout()
    fig.savefig(fig_dir / "11_correlation_heatmap.png", dpi=150)
    plt.close(fig)

    # 12. Battery-wise Cycle Distribution (All 34 NASA Cells)
    op_counts = all_ops.groupby(["battery_id", "operation_type"]).size().unstack(fill_value=0)
    fig, ax = plt.subplots(figsize=(12, 5.2))
    op_counts[["charge", "discharge", "impedance"]].plot(kind="bar", stacked=True, ax=ax, colormap="viridis")
    ax.set_title("12. Operational Record Distribution Across All 34 NASA Battery Cells (N = 7,565)")
    ax.set_xlabel("Battery ID")
    ax.set_ylabel("Record Count")
    ax.legend(title="Operation Type")
    fig.tight_layout()
    fig.savefig(fig_dir / "12_battery_wise_cycle_distribution.png", dpi=150)
    plt.close(fig)

    stats = compute_descriptive_stats(df)
    top_corr = corr_mat["soh_pct"].drop(["capacity_ah", "soh_pct"]).sort_values().to_dict()
    eda_summary = {
        "descriptive_stats": stats,
        "soh_correlations": {k: round(float(v), 4) for k, v in top_corr.items()},
        "figures_generated": sorted(p.name for p in fig_dir.glob("*.png")),
    }
    with open("data/processed/eda_stats.json", "w", encoding="utf-8") as fp:
        json.dump(eda_summary, fp, indent=2)
    return eda_summary


if __name__ == "__main__":
    res = generate_eda_figures()
    print("Generated figures:", len(res["figures_generated"]))
    print("Top SOH correlations:", res["soh_correlations"])
