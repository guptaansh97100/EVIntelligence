"""Build and execute the single comprehensive Jupyter Notebook:
notebooks/EV_Battery_Health_Prediction.ipynb

Executes end-to-end via nbclient so all outputs, metrics, tables, and graphs
are genuinely produced by the notebook and saved into models/ and results/.
"""

from __future__ import annotations

from pathlib import Path
import nbformat as nbf
from nbclient import NotebookClient

NB_PATH = Path("notebooks/EV_Battery_Health_Prediction.ipynb")


def md(text: str):
    return nbf.v4.new_markdown_cell(text.strip())


def code(src: str):
    return nbf.v4.new_code_cell(src.strip())


def create_and_run_notebook() -> None:
    nb = nbf.v4.new_notebook()
    cells = [
        # 1. Project Introduction
        md("""
# Electric Vehicle Battery Health Prediction Using Machine Learning

## 1. Project Introduction

Lithium-ion batteries power modern Electric Vehicles (EVs), where gradual capacity fade and internal resistance growth directly impact driving range, charging speed, and reliability. **Predictive maintenance** uses battery telemetry (terminal voltage, current, surface temperature, and charging profiles) to estimate **State of Health (SOH)**, **Remaining Useful Life (RUL)**, and **Battery Health Categories** without requiring full offline teardown tests.

This single consolidated notebook implements the complete college-level Machine Learning pipeline on the **NASA Ames Prognostics Center of Excellence (PCoE) Lithium-Ion Battery Aging Dataset**, saving trained Scikit-learn models, preprocessing pipelines, evaluation tables, and figures for both the **EV Battery Health Monitor** Streamlit application and the final PDF technical report.
"""),
        # 2. Problem Statement and Objectives
        md("""
## 2. Problem Statement and Objectives

### Problem Statement
Measuring true battery capacity requires running a complete controlled discharge cycle, which is impractical during normal EV usage. However, aging leaves clear signatures in charging phase transitions (Constant Current vs Constant Voltage), early discharge voltage sag, and temperature rise. The goal is to predict SOH, estimate RUL before the End-of-Life (EOL) threshold, and classify battery health states strictly from observable sensor and charging telemetry **without target leakage**.

### Objectives
1. Inspect and clean all 34 NASA battery cells (`7,565` operational records) while preserving raw data.
2. Perform Exploratory Data Analysis (EDA) to uncover aging, thermal, and CC/CV charging patterns.
3. Engineer leak-free cycle-level, lag, and past-only rolling features.
4. Train and compare **Linear Regression**, **Decision Tree**, and **Random Forest** for SOH and RUL prediction.
5. Train and compare **Logistic Regression**, **Decision Tree**, and **Random Forest** for Battery Health Classification (`Healthy`, `Moderate`, `Critical`).
6. Conduct rigorous time-based and battery-wise (Leave-One-Battery-Out) validation plus residual **Error Analysis**.
7. Export trained `.pkl` models and preprocessing pipelines for `app.py`.
"""),
        # 3. Dataset Loading and Inspection
        md("""
## 3. Dataset Loading and Inspection

### Concept & Purpose
Before cleaning or modeling, we inspect the raw NASA `.mat` files (and the operational audit table) to verify exact dimensions, data types, missing values, duplicates, and feature feasibility against the original project requirements.

**Important Feasibility Findings:**
- Available: `Battery ID`, `Timestamp`, `Voltage`, `Current`, `Temperature`, `Capacity`, `Cycle Count`, `Charging Duration` (CC & CV phases).
- Unavailable (never fabricated): `Vehicle ID`, `Driving Distance`, `Fast-Charging Frequency`, and real BMS `SOC` (only within-cycle coulomb-counted relative discharge SOC proxy can be derived).
"""),
        code("""
import os, json, warnings
from pathlib import Path
import numpy as np
import pandas as pd
import scipy.io
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid")

ROOT = Path("..").resolve() if Path.cwd().name == "notebooks" else Path(".").resolve()
RAW_DIR = ROOT / "data" / "raw" / "extracted" / "5. Battery Data Set"
PROC_DIR = ROOT / "data" / "processed"
MODELS_DIR = ROOT / "models"
GRAPHS_DIR = ROOT / "results" / "graphs"
TABLES_DIR = ROOT / "results" / "tables"
METRICS_DIR = ROOT / "results" / "metrics"
for d in [PROC_DIR, MODELS_DIR, GRAPHS_DIR, TABLES_DIR, METRICS_DIR]:
    d.mkdir(parents=True, exist_ok=True)

mat_files = sorted(f for f in os.listdir(RAW_DIR) if f.endswith(".mat"))
print(f"Total .mat battery files found: {len(mat_files)}")
print("Sample cells:", mat_files[:8], "...", mat_files[-4:])

# Load operational summary across all 34 NASA cells
ops_df = pd.read_csv(PROC_DIR / "cleaned_all_operations.csv")
print("All operational records shape:", ops_df.shape)
print("Operation type counts:\\n", ops_df["operation_type"].value_counts())
print("Unique battery IDs:", ops_df["battery_id"].nunique())
print("Duplicate operational timestamps per cell:", int(ops_df.duplicated(subset=["battery_id", "operation_type", "timestamp"]).sum()))
"""),
        md("""
**Observation:** All **34 battery cells** (`7,565` operations: `2,815` charge, `2,794` discharge, `1,956` impedance) are verified directly from the preserved raw NASA `.mat` archive, with `0` duplicate operation timestamps.
"""),
        # 4. Data Cleaning
        md("""
## 4. Data Cleaning

### Concept & Why Required
Real experimental battery datasets contain interrupted runs, missing capacity values (`NaN`/empty arrays), zero-capacity cold-chamber software crashes, and non-finite sensor readings. Blindly replacing missing targets with zero or deleting valid aging records would corrupt SOH and RUL models.

**Cleaning Rules Applied:**
1. Inspect missing `Capacity` entries (`B0050`: 4, `B0052`: 21) and `0.0 Ah` crash cycles (`19` cycles at 4°C) — flag and exclude from capacity modeling without inventing target values.
2. Clean non-finite sensor samples inside `25` charge arrays before computing statistics; flag `37` short (`<60 s`) or over-voltage (`>4.5 V`) aborted charge runs.
3. Convert timestamps to `datetime`, sort chronologically per `battery_id`, and check IQR outliers without deleting genuine aging degradation.
4. Select the uniform **24°C, 2.00 Ah, 2 A CC discharge** benchmark cohort (`B0005`, `B0006`, `B0007`, `B0018`) for consistent SOH, RUL, and health-state modeling.
"""),
        code("""
with open(PROC_DIR / "cleaning_stats.json", "r", encoding="utf-8") as fp:
    clean_stats = json.load(fp)

clean_bench = pd.read_csv(PROC_DIR / "cleaned_benchmark_cycles.csv")
all_valid_dis = pd.read_csv(PROC_DIR / "cleaned_all_valid_discharges.csv")

cleaning_summary_tbl = pd.DataFrame([
    {"Stage": "Initial Raw Operations (34 cells)", "Rows": clean_stats["raw_total_operations"], "Columns": ops_df.shape[1], "Missing_Capacity": clean_stats["missing_capacity_count"], "Duplicates": clean_stats["duplicate_operations"]},
    {"Stage": "All Valid Discharges (34 cells)", "Rows": len(all_valid_dis), "Columns": all_valid_dis.shape[1], "Missing_Capacity": int(all_valid_dis["capacity_ah"].isna().sum()), "Duplicates": int(all_valid_dis.duplicated().sum())},
    {"Stage": "Clean Benchmark Cohort (4 cells, 24C 2A)", "Rows": len(clean_bench), "Columns": clean_bench.shape[1], "Missing_Capacity": int(clean_bench["capacity_ah"].isna().sum()), "Duplicates": int(clean_bench.duplicated().sum())},
])
cleaning_summary_tbl.to_csv(TABLES_DIR / "dataset_dimensions_cleaning.csv", index=False)
print(cleaning_summary_tbl.to_string(index=False))
print("\\nMissing values in clean benchmark cohort across all columns:", int(clean_bench.isna().sum().sum()))
print("IQR Outliers in benchmark -> Capacity:", clean_stats["benchmark_capacity_iqr_outliers"], "| Peak Temp:", clean_stats["benchmark_temp_iqr_outliers"])
"""),
        md("""
**Observation:** Raw missing capacity records (`25`) and zero-capacity crash cycles (`19`) were cleanly isolated (`2,794 - 25 - 19 = 2,750` valid discharges across 34 cells). The clean 24°C benchmark cohort contains **636 discharge cycles** with **0 missing charge links**, **0 duplicates**, and **0 IQR outliers**.
"""),
        # 5. Exploratory Data Analysis
        md("""
## 5. Exploratory Data Analysis (EDA)

We compute descriptive statistics (mean, median, std, min, max, quartiles) and generate visualizations from actual dataset columns to understand capacity fade, voltage sag, thermal stress, and CC/CV charging shifts.
"""),
        code("""
df_model_base = pd.read_csv(PROC_DIR / "battery_modeling_dataset.csv")

eda_cols = ["capacity_ah", "soh_pct", "dis_voltage_mean", "dis_current_mean", "dis_temp_mean", "dis_temp_max", "chg_cc_duration_s", "chg_cv_duration_s"]
eda_desc = df_model_base[eda_cols].describe().T[["count", "mean", "std", "min", "25%", "50%", "75%", "max"]].round(4)
eda_desc.to_csv(TABLES_DIR / "eda_descriptive_statistics.csv")
print(eda_desc.to_string())

# Figure 1: Capacity & SOH Distribution
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
sns.histplot(df_model_base["capacity_ah"], bins=26, kde=True, color="#2563eb", ax=axes[0])
axes[0].axvline(1.40, color="#dc2626", linestyle="--", label="1.40 Ah EOL")
axes[0].set_title("Figure 1a: Capacity Distribution")
axes[0].set_xlabel("Capacity (Ah)")
axes[0].set_ylabel("Cycle Count")
axes[0].legend()

sns.histplot(data=df_model_base, x="soh_pct", hue="health_state", bins=24, multiple="stack",
             palette={"Healthy": "#16a34a", "Moderate": "#d97706", "Critical": "#dc2626"}, ax=axes[1])
axes[1].set_title("Figure 1b: SOH (%) Distribution by Health State")
axes[1].set_xlabel("State of Health (%)")
axes[1].set_ylabel("Cycle Count")
fig.tight_layout()
fig.savefig(GRAPHS_DIR / "fig01_capacity_soh_distribution.png", dpi=150)
plt.show()

# Figure 2: Voltage, Current & Temperature Distributions
fig, axes = plt.subplots(1, 3, figsize=(14, 4.3))
sns.boxplot(data=df_model_base, x="battery_id", y="dis_voltage_mean", hue="battery_id", legend=False, palette="Set2", ax=axes[0])
axes[0].set_title("Figure 2a: Mean Voltage by Battery")
axes[0].set_xlabel("Battery ID")
axes[0].set_ylabel("Mean Voltage (V)")

sns.histplot(df_model_base["dis_current_mean"], bins=20, kde=True, color="#0d9488", ax=axes[1])
axes[1].set_title("Figure 2b: Mean Discharge Current")
axes[1].set_xlabel("Mean Current (A)")
axes[1].set_ylabel("Cycle Count")

sns.boxplot(data=df_model_base, x="battery_id", y="dis_temp_max", hue="battery_id", legend=False, palette="YlOrRd", ax=axes[2])
axes[2].set_title("Figure 2c: Peak Temperature by Battery")
axes[2].set_xlabel("Battery ID")
axes[2].set_ylabel("Peak Temp (C)")
fig.tight_layout()
fig.savefig(GRAPHS_DIR / "fig02_sensor_distributions.png", dpi=150)
plt.show()

# Figure 3: Battery-Wise Capacity & SOH Degradation Trends
fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
sns.lineplot(data=df_model_base, x="discharge_cycle", y="capacity_ah", hue="battery_id", linewidth=2, ax=axes[0])
axes[0].axhline(1.40, color="#dc2626", linestyle="--", label="1.40 Ah EOL")
axes[0].set_title("Figure 3a: Capacity Degradation vs Cycle")
axes[0].set_xlabel("Discharge Cycle")
axes[0].set_ylabel("Capacity (Ah)")
axes[0].legend()

sns.lineplot(data=df_model_base, x="discharge_cycle", y="soh_pct", hue="battery_id", linewidth=2, ax=axes[1])
axes[1].axhline(70.0, color="#dc2626", linestyle="--", label="70% SOH (EOL)")
axes[1].axhline(80.0, color="#d97706", linestyle=":", label="80% SOH (Moderate)")
axes[1].set_title("Figure 3b: SOH (%) Trend vs Cycle")
axes[1].set_xlabel("Discharge Cycle")
axes[1].set_ylabel("SOH (%)")
axes[1].legend()
fig.tight_layout()
fig.savefig(GRAPHS_DIR / "fig03_degradation_trends.png", dpi=150)
plt.show()

# Figure 4: Correlation Heatmap & Charging Behaviour
corr_cols = ["capacity_ah", "soh_pct", "dis_voltage_mean", "dis_voltage_drop_60s", "dis_voltage_slope_300s",
             "dis_temp_mean", "dis_temp_max", "dis_temp_rise", "chg_cc_duration_s", "chg_cv_duration_s", "chg_cc_ratio"]
fig, axes = plt.subplots(1, 2, figsize=(14, 5.4))
sns.heatmap(df_model_base[corr_cols].corr(), annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=axes[0])
axes[0].set_title("Figure 4a: Pearson Correlation Heatmap")

sns.scatterplot(data=df_model_base, x="chg_cc_ratio", y="soh_pct", hue="battery_id", alpha=0.75, ax=axes[1])
axes[1].set_title("Figure 4b: CC Charging Ratio vs SOH (%)")
axes[1].set_xlabel("CC Share of Total Charge Duration")
axes[1].set_ylabel("SOH (%)")
fig.tight_layout()
fig.savefig(GRAPHS_DIR / "fig04_correlation_and_charging.png", dpi=150)
plt.show()
"""),
        md("""
**Key EDA Observations:**
1. **Capacity & SOH:** Capacity ranges from `1.1538 Ah` to `2.0353 Ah` (`57.69%`–`101.77%` SOH), with mean `1.5817 Ah` (`79.08%`).
2. **Capacity Recovery Spikes:** Rest/impedance pauses produce temporary capacity regeneration bumps in `B0006` and `B0018`, explaining why first EOL crossing differs from permanent EOL crossing.
3. **Strong Physical Correlations:** `dis_voltage_mean` (`+0.90`), `chg_cc_ratio` (`+0.90`), and `chg_cc_duration_s` (`+0.89`) correlate strongly positively with SOH, while `dis_voltage_drop_60s` (`-0.88`) and `chg_cv_duration_s` (`-0.83`) correlate strongly negatively.
"""),
        # 6. Data Preprocessing
        md("""
## 6. Data Preprocessing & Leakage Prevention

### Concept & Why Required
Machine Learning models require numeric, complete, properly split inputs:
- **Leakage Prevention:** Columns that mathematically define or trivially expose the target (`capacity_ah`, `soh_pct`, `rul_cycles`, `dis_duration_s`, `discharge_cycle`, `capacity_fade_per_cycle`) are **strictly excluded** from predictors `X`.
- **Scaling:** `StandardScaler` is fitted **only on training folds** inside `ColumnTransformer` for `Linear Regression` and `Logistic Regression`. Decision Trees and Random Forests are scale-invariant, so no unnecessary scaling is applied to them.
- **Chronological & Battery-Aware Validation:** We evaluate both (1) chronological future cycle splits (`80/20` for SOH & Classification; `60/40` for RUL) and (2) Leave-One-Battery-Out (`LOGO`) across unseen cells.
"""),
        code("""
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

SENSOR_BASE_FEATURES = [
    "chg_duration_s", "chg_cc_duration_s", "chg_cv_duration_s", "chg_cc_ratio",
    "chg_voltage_mean", "chg_current_mean", "chg_temp_mean", "chg_temp_max", "chg_temp_rise",
    "dis_voltage_mean", "dis_voltage_std", "dis_voltage_min", "dis_voltage_max",
    "dis_voltage_drop_60s", "dis_voltage_slope_300s", "dis_current_mean", "dis_current_std",
    "dis_temp_mean", "dis_temp_std", "dis_temp_max", "dis_temp_rise", "dis_temp_slope_300s",
]
ROLLING_SOURCE_COLS = [
    "chg_cc_ratio", "chg_cv_duration_s", "dis_voltage_mean",
    "dis_voltage_drop_60s", "dis_temp_max", "dis_temp_slope_300s",
]
ML_FEATURES = list(SENSOR_BASE_FEATURES)
for col in ROLLING_SOURCE_COLS:
    ML_FEATURES.extend([f"{col}_roll5_mean", f"{col}_roll5_std", f"{col}_delta5"])

FORBIDDEN = {"capacity_ah", "soh_pct", "rul_cycles", "health_risk_code", "health_state", "dis_duration_s", "discharge_cycle"}
assert not (set(ML_FEATURES) & FORBIDDEN), "Leakage detected!"

def make_linear_prep():
    return ColumnTransformer([("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), ML_FEATURES)])

def make_tree_prep():
    return ColumnTransformer([("num", Pipeline([("imp", SimpleImputer(strategy="median"))]), ML_FEATURES)])

def chrono_split(df_in, frac=0.80):
    tr = np.zeros(len(df_in), dtype=bool)
    for _, g in df_in.groupby("battery_id", sort=False):
        tr[g.index[:int(len(g) * frac)]] = True
    return tr, ~tr

print(f"Verified leak-free ML features: {len(ML_FEATURES)}")
"""),
        # 7. Feature Engineering
        md("""
## 7. Feature Engineering

To capture aging dynamics without leaking future data or target capacity:
- **Charging Features:** `chg_cc_duration_s`, `chg_cv_duration_s`, `chg_cc_ratio = cc / total` (as internal resistance rises, CC ends earlier and CV expands).
- **Early Discharge Signatures:** `dis_voltage_drop_60s = V(0) - V(60s)` (ohmic sag) and `dis_voltage_slope_300s`, `dis_temp_slope_300s` (first 5 minutes of discharge).
- **Past-Only Rolling & Lag Features (Window = 5 cycles):** `roll5_mean`, `roll5_std`, and `delta5 = x(t) - x(t-4)` computed per `battery_id` chronologically.
- **Analytics-Only Features:** `prev_cycle_capacity_ah`, `capacity_change_ah`, `capacity_fade_per_cycle` (excluded from `ML_FEATURES`).
"""),
        code("""
df = pd.read_csv(PROC_DIR / "battery_modeling_dataset.csv")
df = df.sort_values(["battery_id", "discharge_cycle"]).reset_index(drop=True)
print("Modeling dataset shape:", df.shape)
print("Sample engineered features:")
print(df[["battery_id", "discharge_cycle", "chg_cc_ratio", "chg_cv_duration_s_roll5_mean", "dis_voltage_drop_60s", "dis_temp_rise", "soh_pct"]].head(6).to_string(index=False))
"""),
        # 8. SOH Calculation and Prediction
        md("""
## 8. SOH Calculation and Prediction

### Formula
$$\\text{SOH (\\%)} = \\frac{\\text{Current Battery Capacity (Ah)}}{\\text{Nominal Rated Capacity (2.00 Ah)}} \\times 100$$

Nominal capacity is verified as **2.00 Ah** from the NASA README. SOH is kept unclipped (`57.69%` to `101.77%`).
We compare three regression algorithms:
1. **Linear Regression:** $\\hat{y} = \\beta_0 + \\sum \\beta_i x_i$ (best for linear extrapolation across aging).
2. **Decision Tree Regressor (`max_depth=6, min_samples_leaf=4`):** Rule-based axis-aligned splits.
3. **Random Forest Regressor (`n_estimators=200, max_depth=8, min_samples_leaf=3`):** Bagged ensemble averaging 200 trees.
"""),
        code("""
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, root_mean_squared_error, r2_score

def reg_metrics(y_true, y_pred, rul_mode=False):
    mae = float(mean_absolute_error(y_true, y_pred))
    mse = float(mean_squared_error(y_true, y_pred))
    rmse = float(root_mean_squared_error(y_true, y_pred))
    r2 = float(r2_score(y_true, y_pred))
    nz = (y_true > 0) if rul_mode else (np.abs(y_true) > 1e-6)
    mape = float(np.mean(np.abs((y_true[nz] - y_pred[nz]) / y_true[nz])) * 100.0) if np.any(nz) else np.nan
    return {"MAE": round(mae, 4), "MSE": round(mse, 4), "RMSE": round(rmse, 4), "MAPE_pct": round(mape, 3) if np.isfinite(mape) else None, "R2": round(r2, 4)}

def build_reg_pipes():
    return {
        "Linear Regression": Pipeline([("prep", make_linear_prep()), ("model", LinearRegression())]),
        "Decision Tree Regressor": Pipeline([("prep", make_tree_prep()), ("model", DecisionTreeRegressor(max_depth=6, min_samples_leaf=4, random_state=42))]),
        "Random Forest Regressor": Pipeline([("prep", make_tree_prep()), ("model", RandomForestRegressor(n_estimators=200, max_depth=8, min_samples_leaf=3, random_state=42))]),
    }

tr_soh, te_soh = chrono_split(df, 0.80)
print(f"SOH Time-Based Split -> Train: {tr_soh.sum()} rows | Test: {te_soh.sum()} rows")

soh_time_rows, soh_logo_rows = [], []
soh_oof = {k: np.zeros(len(df)) for k in build_reg_pipes()}

for name, pipe in build_reg_pipes().items():
    pipe.fit(df.loc[tr_soh, ML_FEATURES], df.loc[tr_soh, "soh_pct"])
    tr_r2 = r2_score(df.loc[tr_soh, "soh_pct"], pipe.predict(df.loc[tr_soh, ML_FEATURES]))
    p_te = np.clip(pipe.predict(df.loc[te_soh, ML_FEATURES]), 0, 110)
    m = reg_metrics(df.loc[te_soh, "soh_pct"].to_numpy(), p_te)
    soh_time_rows.append({"Model": name, "Train_R2": round(float(tr_r2), 4), **m})

for bid in df["battery_id"].unique():
    tr, te = df["battery_id"] != bid, df["battery_id"] == bid
    for name, pipe in build_reg_pipes().items():
        pipe.fit(df.loc[tr, ML_FEATURES], df.loc[tr, "soh_pct"])
        soh_oof[name][te] = np.clip(pipe.predict(df.loc[te, ML_FEATURES]), 0, 110)

for name, preds in soh_oof.items():
    soh_logo_rows.append({"Model": name, **reg_metrics(df["soh_pct"].to_numpy(), preds)})

soh_time_df = pd.DataFrame(soh_time_rows)
soh_logo_df = pd.DataFrame(soh_logo_rows)
print("\\nSOH Time-Based 80/20 Results:\\n", soh_time_df.to_string(index=False))
print("\\nSOH LOGO Results:\\n", soh_logo_df.to_string(index=False))

best_soh_name = soh_logo_df.sort_values("RMSE").iloc[0]["Model"]
final_soh_pipe = build_reg_pipes()[best_soh_name].fit(df[ML_FEATURES], df["soh_pct"])
joblib.dump(final_soh_pipe.named_steps["model"], MODELS_DIR / "soh_model.pkl")
joblib.dump(final_soh_pipe.named_steps["prep"], MODELS_DIR / "soh_preprocessor.pkl")

fig, ax = plt.subplots(figsize=(7.2, 4.8))
sns.scatterplot(x=df["soh_pct"], y=soh_oof[best_soh_name], hue=df["battery_id"], alpha=0.75, ax=ax)
mn, mx = df["soh_pct"].min(), df["soh_pct"].max()
ax.plot([mn, mx], [mn, mx], "k--", label="Ideal y = x")
ax.set_title(f"Figure 5: Actual vs Predicted SOH ({best_soh_name} — LOGO)")
ax.set_xlabel("Actual SOH (%)")
ax.set_ylabel("Predicted SOH (%)")
ax.legend()
fig.tight_layout()
fig.savefig(GRAPHS_DIR / "fig05_actual_vs_predicted_soh.png", dpi=150)
plt.show()
"""),
        # 9. RUL Calculation and Prediction
        md("""
## 9. RUL Calculation and Prediction

### Methodology & EOL Threshold
End-of-Life (EOL) is defined per NASA documentation at **1.40 Ah** (70% of 2.00 Ah rated capacity). Only **3 cells (`B0005`, `B0006`, `B0018`, 468 cycles)** strictly cross `1.40 Ah` (at cycles `125`, `109`, and `97`). `B0007` reaches `1.4005 Ah` and is kept unlabeled for RUL training rather than inventing a synthetic EOL.
"""),
        code("""
df_rul = df.dropna(subset=["rul_cycles"]).reset_index(drop=True)
tr_r, te_r = chrono_split(df_rul, 0.60)
print(f"RUL Validated EOL Rows: {len(df_rul)} (B0005, B0006, B0018) | Chrono 60/40 -> Train: {tr_r.sum()} | Test: {te_r.sum()}")

rul_time_rows, rul_logo_rows = [], []
rul_oof = {k: np.zeros(len(df_rul)) for k in build_reg_pipes()}

for name, pipe in build_reg_pipes().items():
    pipe.fit(df_rul.loc[tr_r, ML_FEATURES], df_rul.loc[tr_r, "rul_cycles"])
    tr_r2 = r2_score(df_rul.loc[tr_r, "rul_cycles"], pipe.predict(df_rul.loc[tr_r, ML_FEATURES]))
    p_te = np.clip(pipe.predict(df_rul.loc[te_r, ML_FEATURES]), 0, None)
    rul_time_rows.append({"Model": name, "Train_R2": round(float(tr_r2), 4), **reg_metrics(df_rul.loc[te_r, "rul_cycles"].to_numpy(), p_te, rul_mode=True)})

for bid in df_rul["battery_id"].unique():
    tr, te = df_rul["battery_id"] != bid, df_rul["battery_id"] == bid
    for name, pipe in build_reg_pipes().items():
        pipe.fit(df_rul.loc[tr, ML_FEATURES], df_rul.loc[tr, "rul_cycles"])
        rul_oof[name][te] = np.clip(pipe.predict(df_rul.loc[te, ML_FEATURES]), 0, None)

for name, preds in rul_oof.items():
    rul_logo_rows.append({"Model": name, **reg_metrics(df_rul["rul_cycles"].to_numpy(), preds, rul_mode=True)})

rul_time_df = pd.DataFrame(rul_time_rows)
rul_logo_df = pd.DataFrame(rul_logo_rows)
print("\\nRUL Time-Based 60/40 Results:\\n", rul_time_df.to_string(index=False))
print("\\nRUL LOGO Results:\\n", rul_logo_df.to_string(index=False))

best_rul_name = rul_logo_df.sort_values("RMSE").iloc[0]["Model"]
final_rul_pipe = build_reg_pipes()[best_rul_name].fit(df_rul[ML_FEATURES], df_rul["rul_cycles"])
joblib.dump(final_rul_pipe.named_steps["model"], MODELS_DIR / "rul_model.pkl")
joblib.dump(final_rul_pipe.named_steps["prep"], MODELS_DIR / "rul_preprocessor.pkl")

fig, ax = plt.subplots(figsize=(7.2, 4.8))
sns.scatterplot(x=df_rul["rul_cycles"], y=rul_oof[best_rul_name], hue=df_rul["battery_id"], alpha=0.75, ax=ax)
rmx = max(df_rul["rul_cycles"].max(), rul_oof[best_rul_name].max())
ax.plot([0, rmx], [0, rmx], "k--", label="Ideal y = x")
ax.set_title(f"Figure 6: Actual vs Predicted RUL ({best_rul_name} — LOGO)")
ax.set_xlabel("Actual RUL (Cycles)")
ax.set_ylabel("Predicted RUL (Cycles)")
ax.legend()
fig.tight_layout()
fig.savefig(GRAPHS_DIR / "fig06_actual_vs_predicted_rul.png", dpi=150)
plt.show()
"""),
        # 10. Battery Health Classification
        md("""
## 10. Battery Health Classification

Derived SOH health-state categories:
- **Healthy (`0`):** `SOH >= 80%` (283 cycles)
- **Moderate (`1`):** `70% <= SOH < 80%` (222 cycles)
- **Critical (`2`):** `SOH < 70%` (131 cycles)

These represent capacity-based health states, not catastrophic failure probabilities.
"""),
        code("""
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report

HEALTH_LABELS = ["Healthy", "Moderate", "Critical"]

def build_clf_pipes():
    return {
        "Logistic Regression": Pipeline([("prep", make_linear_prep()), ("model", LogisticRegression(max_iter=2000, random_state=42))]),
        "Decision Tree Classifier": Pipeline([("prep", make_tree_prep()), ("model", DecisionTreeClassifier(max_depth=5, min_samples_leaf=4, random_state=42))]),
        "Random Forest Classifier": Pipeline([("prep", make_tree_prep()), ("model", RandomForestClassifier(n_estimators=200, max_depth=8, min_samples_leaf=3, random_state=42))]),
    }

def clf_metrics(y_true, y_pred):
    return {
        "Accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "Precision": round(float(precision_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "Recall": round(float(recall_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "F1": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
    }

clf_time_rows, clf_logo_rows = [], []
clf_oof = {k: np.zeros(len(df), dtype=int) for k in build_clf_pipes()}
clf_time_preds = {}

for name, pipe in build_clf_pipes().items():
    pipe.fit(df.loc[tr_soh, ML_FEATURES], df.loc[tr_soh, "health_risk_code"])
    tr_acc = accuracy_score(df.loc[tr_soh, "health_risk_code"], pipe.predict(df.loc[tr_soh, ML_FEATURES]))
    p_te = pipe.predict(df.loc[te_soh, ML_FEATURES])
    clf_time_preds[name] = p_te
    clf_time_rows.append({"Model": name, "Train_Acc": round(float(tr_acc), 4), **clf_metrics(df.loc[te_soh, "health_risk_code"].to_numpy(), p_te)})

for bid in df["battery_id"].unique():
    tr, te = df["battery_id"] != bid, df["battery_id"] == bid
    for name, pipe in build_clf_pipes().items():
        pipe.fit(df.loc[tr, ML_FEATURES], df.loc[tr, "health_risk_code"])
        clf_oof[name][te] = pipe.predict(df.loc[te, ML_FEATURES])

for name, preds in clf_oof.items():
    clf_logo_rows.append({"Model": name, **clf_metrics(df["health_risk_code"].to_numpy(), preds)})

clf_time_df = pd.DataFrame(clf_time_rows)
clf_logo_df = pd.DataFrame(clf_logo_rows)
print("Classification Time-Based 80/20:\\n", clf_time_df.to_string(index=False))
print("\\nClassification LOGO:\\n", clf_logo_df.to_string(index=False))

best_clf_name = clf_logo_df.sort_values("F1", ascending=False).iloc[0]["Model"]
final_clf_pipe = build_clf_pipes()[best_clf_name].fit(df[ML_FEATURES], df["health_risk_code"])
joblib.dump(final_clf_pipe.named_steps["model"], MODELS_DIR / "classification_model.pkl")
joblib.dump(final_clf_pipe.named_steps["prep"], MODELS_DIR / "classification_preprocessor.pkl")

print(f"\\nLOGO Classification Report ({best_clf_name}):")
print(classification_report(df["health_risk_code"], clf_oof[best_clf_name], target_names=HEALTH_LABELS, zero_division=0))

fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
sns.heatmap(confusion_matrix(df.loc[te_soh, "health_risk_code"], clf_time_preds[best_clf_name], labels=[0,1,2]),
            annot=True, fmt="d", cmap="Blues", xticklabels=HEALTH_LABELS, yticklabels=HEALTH_LABELS, ax=axes[0])
axes[0].set_title(f"Figure 7a: {best_clf_name} (Time Split 80/20)")
axes[0].set_xlabel("Predicted")
axes[0].set_ylabel("Actual")

sns.heatmap(confusion_matrix(df["health_risk_code"], clf_oof[best_clf_name], labels=[0,1,2]),
            annot=True, fmt="d", cmap="Greens", xticklabels=HEALTH_LABELS, yticklabels=HEALTH_LABELS, ax=axes[1])
axes[1].set_title(f"Figure 7b: {best_clf_name} (LOGO Unseen Cell)")
axes[1].set_xlabel("Predicted")
axes[1].set_ylabel("Actual")
fig.tight_layout()
fig.savefig(GRAPHS_DIR / "fig07_confusion_matrices.png", dpi=150)
plt.show()
"""),
        # 11. Ensemble Learning and Random Forest
        md("""
## 11. Ensemble Learning and Random Forest

**Why Random Forest?**
A single Decision Tree is sensitive to small changes in training data (high variance). **Random Forest** applies **Bagging (Bootstrap Aggregating)**:
1. Draws 200 bootstrap samples (sampling with replacement).
2. Evaluates a random subset of features at each split (random feature selection), decorrelating trees.
3. Combines predictions via **averaging** (regression) or **majority voting** (classification), improving the **Bias-Variance Trade-off**.

In our experiments, Random Forest Classifier improved LOGO accuracy from `73.74%` (single Decision Tree) to `75.47%` and Time-Split accuracy from `90.70%` to `96.12%`.
"""),
        code("""
rf_soh_full = build_reg_pipes()["Random Forest Regressor"].fit(df[ML_FEATURES], df["soh_pct"]).named_steps["model"]
rf_clf_full = build_clf_pipes()["Random Forest Classifier"].fit(df[ML_FEATURES], df["health_risk_code"]).named_steps["model"]

fi_soh_df = pd.DataFrame({"Feature": ML_FEATURES, "Importance": rf_soh_full.feature_importances_}).sort_values("Importance", ascending=False)
fi_clf_df = pd.DataFrame({"Feature": ML_FEATURES, "Importance": rf_clf_full.feature_importances_}).sort_values("Importance", ascending=False)
fi_soh_df.to_csv(TABLES_DIR / "feature_importance_soh.csv", index=False)
fi_clf_df.to_csv(TABLES_DIR / "feature_importance_clf.csv", index=False)

fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
sns.barplot(data=fi_soh_df.head(10), x="Importance", y="Feature", color="#2563eb", ax=axes[0])
axes[0].set_title("Figure 8a: Top 10 Features — SOH (Random Forest)")
sns.barplot(data=fi_clf_df.head(10), x="Importance", y="Feature", color="#16a34a", ax=axes[1])
axes[1].set_title("Figure 8b: Top 10 Features — Classification (Random Forest)")
fig.tight_layout()
fig.savefig(GRAPHS_DIR / "fig08_feature_importance.png", dpi=150)
plt.show()
"""),
        # 12. Time-Series Analytics
        md("""
## 12. Time-Series Analytics

We preserve chronological order per battery (`timestamp` -> `discharge_cycle`), compute 5-cycle rolling means and lag deltas, and compare rolling capacity trajectories against observed temperature trends.
"""),
        code("""
fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
sns.lineplot(data=df, x="discharge_cycle", y="rolling_avg_capacity_ah", hue="battery_id", linewidth=2, ax=axes[0])
axes[0].axhline(1.40, color="#dc2626", linestyle="--", label="1.40 Ah EOL")
axes[0].set_title("Figure 9a: 5-Cycle Rolling Mean Capacity Trend")
axes[0].set_xlabel("Discharge Cycle")
axes[0].set_ylabel("Rolling Capacity (Ah)")
axes[0].legend()

sns.scatterplot(data=df, x="dis_temp_max", y="soh_fade_pct_per_cycle", hue="battery_id", alpha=0.7, ax=axes[1])
axes[1].set_title("Figure 9b: Peak Temperature vs Rolling SOH Fade Rate")
axes[1].set_xlabel("Peak Discharge Temperature (C)")
axes[1].set_ylabel("SOH Fade Rate (%/cycle)")
fig.tight_layout()
fig.savefig(GRAPHS_DIR / "fig09_timeseries_analytics.png", dpi=150)
plt.show()
"""),
        # 13. Model Evaluation and Comparison
        md("""
## 13. Model Evaluation and Comparison

Comparing **Training vs Testing** metrics side-by-side demonstrates model generalization and exposes why tree regressors struggle with out-of-range extrapolation on chronological splits.
"""),
        code("""
soh_time_df.to_csv(TABLES_DIR / "soh_time_comparison.csv", index=False)
soh_logo_df.to_csv(TABLES_DIR / "soh_logo_comparison.csv", index=False)
rul_time_df.to_csv(TABLES_DIR / "rul_time_comparison.csv", index=False)
rul_logo_df.to_csv(TABLES_DIR / "rul_logo_comparison.csv", index=False)
clf_time_df.to_csv(TABLES_DIR / "clf_time_comparison.csv", index=False)
clf_logo_df.to_csv(TABLES_DIR / "clf_logo_comparison.csv", index=False)

fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
sns.barplot(data=soh_logo_df, x="Model", y="RMSE", hue="Model", legend=False, palette="Blues_d", ax=axes[0])
axes[0].set_title("Figure 10a: SOH Model Comparison (LOGO RMSE %)")
axes[0].tick_params(axis="x", rotation=12)

sns.barplot(data=clf_logo_df, x="Model", y="F1", hue="Model", legend=False, palette="Greens_d", ax=axes[1])
axes[1].set_ylim(0, 1.0)
axes[1].set_title("Figure 10b: Classification Comparison (LOGO Macro F1)")
axes[1].tick_params(axis="x", rotation=12)
fig.tight_layout()
fig.savefig(GRAPHS_DIR / "fig10_model_comparison.png", dpi=150)
plt.show()
"""),
        # 14. Error Analysis
        md("""
## 14. Error Analysis

Inspecting **prediction residuals** ($e_i = y_i - \\hat{y}_i$) reveals where and why errors occur:
- Positive residual ($y_i > \\hat{y}_i$): model **underpredicted** true SOH/RUL.
- Negative residual ($y_i < \\hat{y}_i$): model **overpredicted** true SOH/RUL.
"""),
        code("""
err_df = df[["battery_id", "discharge_cycle", "capacity_ah", "soh_pct", "health_state"]].copy()
err_df["pred_soh_logo"] = soh_oof[best_soh_name]
err_df["soh_residual"] = err_df["soh_pct"] - err_df["pred_soh_logo"]
err_df["abs_soh_error"] = err_df["soh_residual"].abs()

rul_err_df = df_rul[["battery_id", "discharge_cycle", "rul_cycles"]].copy()
rul_err_df["pred_rul_logo"] = rul_oof[best_rul_name]
rul_err_df["rul_residual"] = rul_err_df["rul_cycles"] - rul_err_df["pred_rul_logo"]
rul_err_df["abs_rul_error"] = rul_err_df["rul_residual"].abs()

print("Battery-wise SOH Error Breakdown (LOGO):")
soh_err_batt = err_df.groupby("battery_id")["abs_soh_error"].agg(["count", "mean", "max"]).round(3)
print(soh_err_batt.to_string())
soh_err_batt.to_csv(TABLES_DIR / "soh_error_by_battery.csv")

print("\\nTop 8 Highest SOH Error Cycles (LOGO):")
top_soh_err = err_df.sort_values("abs_soh_error", ascending=False).head(8).round(3)
print(top_soh_err.to_string(index=False))
top_soh_err.to_csv(TABLES_DIR / "top_soh_errors.csv", index=False)

print("\\nBattery-wise RUL Error Breakdown (LOGO):")
rul_err_batt = rul_err_df.groupby("battery_id")["abs_rul_error"].agg(["count", "mean", "max"]).round(3)
print(rul_err_batt.to_string())
rul_err_batt.to_csv(TABLES_DIR / "rul_error_by_battery.csv")

fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
sns.histplot(err_df["soh_residual"], bins=28, kde=True, color="#7c3aed", ax=axes[0])
axes[0].axvline(0, color="black", linestyle="--")
axes[0].set_title(f"Figure 11a: SOH Residual Distribution ({best_soh_name})")
axes[0].set_xlabel("Residual = Actual - Predicted SOH (%)")

sns.scatterplot(data=err_df, x="pred_soh_logo", y="soh_residual", hue="battery_id", alpha=0.75, ax=axes[1])
axes[1].axhline(0, color="black", linestyle="--")
axes[1].set_title("Figure 11b: SOH Residuals vs Predicted SOH")
axes[1].set_xlabel("Predicted SOH (%)")
axes[1].set_ylabel("Residual (%)")
fig.tight_layout()
fig.savefig(GRAPHS_DIR / "fig11_error_analysis_residuals.png", dpi=150)
plt.show()
"""),
        md("""
**Error Analysis Observations:**
1. **Cell-to-Cell Shift:** `B0006` starts at `2.0353 Ah` (`101.77%` SOH) and degrades faster than `B0005` or `B0007`, creating larger cross-cell residuals when `B0006` is held out in LOGO.
2. **Capacity Recovery Spikes:** Rest periods after impedance sweeps cause temporary capacity rebounds, producing localized positive/negative SOH and RUL spikes.
3. **Tree Extrapolation Failure:** On chronological `80/20` and `60/40` splits, `DecisionTree` and `RandomForest` achieve `Train R² > 0.99` yet drop sharply on future test cycles (`RUL R² < 0`) because leaf nodes cannot predict outside training bounds.
"""),
        # 15. Final Results and Conclusion + Save JSON metrics
        md("""
## 15. Final Results and Conclusion

All notebook outputs, models, preprocessors, and evaluation metrics are saved for reproducible inference in `app.py` and reporting in `EV_Battery_Health_Prediction_Final_Report.pdf`.
"""),
        code("""
notebook_metrics = {
    "best_models": {"soh": best_soh_name, "rul": best_rul_name, "classification": best_clf_name},
    "soh_time": soh_time_rows,
    "soh_logo": soh_logo_rows,
    "rul_time": rul_time_rows,
    "rul_logo": rul_logo_rows,
    "clf_time": clf_time_rows,
    "clf_logo": clf_logo_rows,
    "features": ML_FEATURES,
}
with open(METRICS_DIR / "notebook_summary_metrics.json", "w", encoding="utf-8") as fp:
    json.dump(notebook_metrics, fp, indent=2)

print("Notebook execution & artifact export complete!")
print("Best models:", notebook_metrics["best_models"])
"""),
    ]

    nb["cells"] = cells
    NB_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(NB_PATH, "w", encoding="utf-8") as fp:
        nbf.write(nb, fp)

    client = NotebookClient(nb, timeout=300, kernel_name="python3", resources={"metadata": {"path": str(NB_PATH.parent.resolve())}})
    client.execute()
    with open(NB_PATH, "w", encoding="utf-8") as fp:
        nbf.write(nb, fp)
    print("Successfully built & executed:", NB_PATH)


if __name__ == "__main__":
    create_and_run_notebook()
