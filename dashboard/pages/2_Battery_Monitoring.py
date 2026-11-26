"""Page 3: Battery Monitoring — Per-Cell Capacity, SOH, Voltage, Current & Temperature Trends."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import pandas as pd
import plotly.express as px
import streamlit as st

from dashboard.utils import apply_ev_theme, load_datasets

st.set_page_config(page_title="Battery Monitoring", page_icon="🔍", layout="wide")
apply_ev_theme()

data = load_datasets()
df = data["modeling"]
ts = data["timeseries"]

st.title("🔍 Battery Health Monitoring")
st.caption("Page 3: Individual Battery Telemetry, Cycle Trends & Time-Series Sensor Waveforms")

batteries = sorted(df["battery_id"].unique().tolist())
sel_batt = st.selectbox("Select Battery ID", batteries, index=0)

bdf = df[df["battery_id"] == sel_batt].sort_values("discharge_cycle")
bts = ts[ts["battery_id"] == sel_batt]
last = bdf.iloc[-1]
eol_val = str(int(last["eol_cycle"])) if pd.notna(last["eol_cycle"]) else "Not Reached (1.4005 Ah min)"

k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Battery ID", sel_batt)
k2.metric("Total Cycles", f"{len(bdf)}")
k3.metric("Initial → Final Capacity", f"{bdf['capacity_ah'].iloc[0]:.3f} → {last['capacity_ah']:.3f} Ah")
k4.metric("Final SOH", f"{last['soh_pct']:.2f}%")
k5.metric("First EOL Cycle", eol_val)

r1c1, r1c2 = st.columns(2)
with r1c1:
    fig_cap = px.line(
        bdf, x="discharge_cycle", y="capacity_ah",
        title=f"{sel_batt}: Capacity Trend (Ah)",
        labels={"discharge_cycle": "Discharge Cycle", "capacity_ah": "Capacity (Ah)"},
    )
    fig_cap.add_hline(y=1.40, line_dash="dash", line_color="#dc2626", annotation_text="1.40 Ah EOL")
    st.plotly_chart(fig_cap, width="stretch")

with r1c2:
    fig_soh = px.line(
        bdf, x="discharge_cycle", y="soh_pct",
        title=f"{sel_batt}: SOH Trend (%)",
        labels={"discharge_cycle": "Discharge Cycle", "soh_pct": "SOH (%)"},
    )
    fig_soh.add_hline(y=70.0, line_dash="dash", line_color="#dc2626", annotation_text="70% EOL")
    st.plotly_chart(fig_soh, width="stretch")

r2c1, r2c2 = st.columns(2)
with r2c1:
    fig_v = px.line(
        bdf, x="discharge_cycle", y=["dis_voltage_mean", "dis_voltage_min"],
        title=f"{sel_batt}: Mean & Minimum Discharge Voltage Trend",
        labels={"discharge_cycle": "Discharge Cycle", "value": "Voltage (V)"},
    )
    st.plotly_chart(fig_v, width="stretch")

with r2c2:
    fig_t = px.line(
        bdf, x="discharge_cycle", y=["dis_temp_mean", "dis_temp_max", "rolling_temp_avg_c"],
        title=f"{sel_batt}: Mean, Peak & 5-Cycle Rolling Temperature Trend",
        labels={"discharge_cycle": "Discharge Cycle", "value": "Temperature (°C)"},
    )
    st.plotly_chart(fig_t, width="stretch")

r3c1, r3c2 = st.columns(2)
with r3c1:
    fig_i = px.line(
        bdf, x="discharge_cycle", y=["dis_current_mean", "chg_current_mean"],
        title=f"{sel_batt}: Mean Discharge & Charge Current Trend",
        labels={"discharge_cycle": "Discharge Cycle", "value": "Current (A)"},
    )
    st.plotly_chart(fig_i, width="stretch")

with r3c2:
    avail_cycs = sorted(bts["discharge_cycle"].unique().tolist())
    sel_cycs = sorted({avail_cycs[0], avail_cycs[len(avail_cycs) // 2], avail_cycs[-1]})
    wdf = bts[bts["discharge_cycle"].isin(sel_cycs)].copy()
    wdf["Stage"] = wdf["discharge_cycle"].apply(lambda c: f"Cycle {c}")
    fig_wave = px.line(
        wdf, x="elapsed_time_s", y="voltage_v", color="Stage",
        title=f"{sel_batt}: Within-Cycle Voltage Profile (Early vs Mid vs Late)",
        labels={"elapsed_time_s": "Elapsed Time (s)", "voltage_v": "Terminal Voltage (V)"},
    )
    st.plotly_chart(fig_wave, width="stretch")

st.subheader(f"{sel_batt} Cycle Records")
st.dataframe(
    bdf[["discharge_cycle", "timestamp", "capacity_ah", "soh_pct", "health_state", "rul_cycles",
         "dis_voltage_mean", "dis_temp_max", "chg_cc_duration_s", "chg_cv_duration_s"]],
    width="stretch",
    hide_index=True,
)
