"""Page 2: Dataset Analysis — Preview, Cleaning Summary, EDA & Correlation Heatmap."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import pandas as pd
import plotly.express as px
import streamlit as st

from dashboard.utils import FIGURES_DIR, apply_ev_theme, load_datasets, load_json_metadata

st.set_page_config(page_title="Dataset Analysis", page_icon="📊", layout="wide")
apply_ev_theme()

data = load_datasets()
meta = load_json_metadata()
df = data["modeling"]
all_ops = data["all_ops"]
cleaning = meta["cleaning"]
eda = meta["eda"]

st.title("📊 Dataset Analysis & Exploratory Data Analysis")
st.caption("Page 2: Raw 34-Cell Inspection, Cleaning Summary, Descriptive Statistics, and EDA Visualizations")

# Cleaning Summary KPIs
c1, c2, c3, c4 = st.columns(4)
c1.metric("Raw Operational Records", f"{cleaning['raw_total_operations']:,}")
c2.metric("Missing Capacities Flagged", f"{cleaning['missing_capacity_count']}")
c3.metric("Zero-Capacity Crash Runs", f"{cleaning['zero_capacity_count']}")
c4.metric("Clean Benchmark Cycles", f"{cleaning['cleaned_benchmark_cycles']}")

st.subheader("1. Dataset Preview (Clean Modeling Dataset)")
st.dataframe(df.head(20), width="stretch", hide_index=True)

col1, col2 = st.columns(2)
with col1:
    st.subheader("2. Descriptive Statistics Summary")
    stats_df = pd.DataFrame(eda["descriptive_stats"]).T.reset_index()
    stats_df = stats_df.rename(columns={"index": "Feature"})
    st.dataframe(stats_df, width="stretch", hide_index=True)

with col2:
    st.subheader("3. Missing Values & Cleaning Audit")
    audit_df = pd.DataFrame(
        [
            ("Unique Battery Cells", str(cleaning["raw_unique_batteries"]), "All 34 verified"),
            ("Raw Charge / Discharge / Impedance", f"{cleaning['raw_charge_cycles']} / {cleaning['raw_discharge_cycles']} / {cleaning['raw_impedance_records']}", "Total = 7,565"),
            ("Missing Capacity Entries", str(cleaning["missing_capacity_count"]), "B0050 (4) & B0052 (21) flagged"),
            ("Zero Capacity Crash Runs", str(cleaning["zero_capacity_count"]), "4°C cold-chamber runs flagged"),
            ("Non-Finite Sensor Charge Cycles", str(cleaning["nonfinite_charge_cycles"]), "Filtered invalid points before stats"),
            ("Duplicate Operations / Cycles", f"{cleaning['duplicate_operations']} / {cleaning['duplicate_paired_cycles']}", "Zero duplicates found"),
            ("Missing ML Features in Benchmark", "0", "40/40 ML features complete"),
        ],
        columns=["Audit Item", "Count", "Resolution"],
    )
    st.table(audit_df)

st.subheader("4. Correlation Heatmap (Capacity, SOH & Sensor Features)")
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
corr_mat = df[corr_cols].corr().round(2)
fig_hm = px.imshow(
    corr_mat,
    text_auto=True,
    color_continuous_scale="RdBu_r",
    zmin=-1,
    zmax=1,
    title="Pearson Correlation Matrix",
)
st.plotly_chart(fig_hm, width="stretch")

st.subheader("5. Saved EDA Figures Gallery")
eda_figs = sorted(FIGURES_DIR.glob("0*.png")) + sorted(FIGURES_DIR.glob("1[0-2]*.png"))
cols = st.columns(2)
for idx, fp in enumerate(eda_figs):
    with cols[idx % 2]:
        st.image(str(fp), caption=fp.stem.replace("_", " ").title(), width="stretch")
