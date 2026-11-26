"""Page 1: Overview — EV Battery Health Analytics Dashboard."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import pandas as pd
import plotly.express as px
import streamlit as st

from dashboard.utils import RISK_COLORS, apply_ev_theme, load_datasets, load_json_metadata

st.set_page_config(
    page_title="EV Battery Health Analytics Dashboard",
    page_icon="🔋",
    layout="wide",
)
apply_ev_theme()

data = load_datasets()
meta = load_json_metadata()
cleaning = meta["cleaning"]
df = data["modeling"]
all_ops = data["all_ops"]

st.title("🔋 EV Battery Health Analytics Dashboard")
st.caption(
    "Page 1: Overview | NASA PCoE Lithium-Ion Battery Aging Dataset | "
    "SOH Regression, RUL Estimation (1.40 Ah EOL), & Health-State Classification"
)

# Fleet-wide NASA totals + Benchmark modeling summary
latest_bench = df.sort_values("discharge_cycle").groupby("battery_id").tail(1)
n_healthy = int((latest_bench["health_state"] == "Healthy").sum())
n_moderate = int((latest_bench["health_state"] == "Moderate").sum())
n_critical = int((latest_bench["health_state"] == "Critical").sum())

st.subheader("Fleet & Dataset Overview KPIs")
c1, c2, c3, c4 = st.columns(4)
c1.metric("Total Battery Cells (NASA)", f"{cleaning['raw_unique_batteries']}")
c2.metric("Total Charge Cycles", f"{cleaning['raw_charge_cycles']:,}")
c3.metric("Total Discharge Cycles", f"{cleaning['raw_discharge_cycles']:,}")
c4.metric("Impedance Records", f"{cleaning['raw_impedance_records']:,}")

c5, c6, c7, c8 = st.columns(4)
c5.metric("Average SOH (Benchmark Cohort)", f"{df['soh_pct'].mean():.2f}%")
c6.metric("Average Capacity (Benchmark)", f"{df['capacity_ah'].mean():.3f} Ah")
c7.metric("Healthy / Moderate Cells (Latest)", f"{n_healthy} / {n_moderate}")
c8.metric("Critical Cells (Latest < 70% SOH)", f"{n_critical} / {len(latest_bench)}")

st.markdown("---")
col_l, col_r = st.columns([1.4, 1])
with col_l:
    fig_deg = px.line(
        df,
        x="discharge_cycle",
        y="soh_pct",
        color="battery_id",
        title="State of Health (SOH %) Degradation Across Benchmark Cells",
        labels={"discharge_cycle": "Discharge Cycle", "soh_pct": "SOH (%)", "battery_id": "Battery ID"},
    )
    fig_deg.add_hline(y=80.0, line_dash="dot", line_color="#d97706", annotation_text="80% Moderate Threshold")
    fig_deg.add_hline(y=70.0, line_dash="dash", line_color="#dc2626", annotation_text="70% Critical / EOL (1.40 Ah)")
    st.plotly_chart(fig_deg, width="stretch")

with col_r:
    cycle_dist = df["health_state"].value_counts().reset_index()
    cycle_dist.columns = ["Health State", "Cycles"]
    fig_pie = px.pie(
        cycle_dist,
        names="Health State",
        values="Cycles",
        color="Health State",
        color_discrete_map=RISK_COLORS,
        title="Cycle-Level Health-State Distribution (N = 636)",
        hole=0.42,
    )
    st.plotly_chart(fig_pie, width="stretch")

st.subheader("Latest Battery Status Table (Benchmark 2.00 Ah 24°C Cohort)")
summary_tbl = latest_bench[
    ["battery_id", "discharge_cycle", "capacity_ah", "soh_pct", "eol_cycle", "health_state", "dis_temp_max"]
].copy()
summary_tbl.columns = [
    "Battery ID",
    "Total Discharge Cycles",
    "Final Capacity (Ah)",
    "Final SOH (%)",
    "First EOL Cycle (<=1.40 Ah)",
    "Final Health State",
    "Last Cycle Peak Temp (°C)",
]
summary_tbl["First EOL Cycle (<=1.40 Ah)"] = summary_tbl["First EOL Cycle (<=1.40 Ah)"].apply(
    lambda x: str(int(x)) if pd.notna(x) else "Not Reached (min 1.4005 Ah)"
)
st.dataframe(summary_tbl, width="stretch", hide_index=True)

st.info(
    "**Navigation:** Use the left sidebar to open **Dataset Analysis**, **Battery Monitoring**, **SOH Prediction**, "
    "**RUL Prediction**, **Health-State Classification**, **Model Performance**, and **Reports and Downloads**."
)
