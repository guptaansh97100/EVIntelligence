"""Page 4: SOH Prediction — Saved Model Inference, Actual vs Predicted & Diagnostics."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from dashboard.utils import apply_ev_theme, load_datasets, load_json_metadata, load_saved_models
from src.recommendations import generate_recommendations

st.set_page_config(page_title="SOH Prediction", page_icon="⚡", layout="wide")
apply_ev_theme()

data = load_datasets()
meta = load_json_metadata()
models = load_saved_models()

df = data["modeling"]
logo_df = data["logo_oof"]
metrics = meta["metrics"]
features = metrics["dataset_summary"]["features"]
best_soh = metrics["best_models"]["soh"]

st.title("⚡ State of Health (SOH) Prediction")
st.caption(f"Page 4: Loaded Saved Model (`{best_soh}` + `soh_preprocessor.pkl`) | Unclipped Capacity-Based SOH (%)")

col_in, col_out = st.columns([1, 1.8])
with col_in:
    st.subheader("Select Battery Cycle or Adjust Telemetry")
    batteries = sorted(df["battery_id"].unique().tolist())
    sel_batt = st.selectbox("Battery ID", batteries, index=0)
    bdf = df[df["battery_id"] == sel_batt].sort_values("discharge_cycle")
    sel_cyc = st.slider("Discharge Cycle", 1, int(bdf["discharge_cycle"].max()), int(bdf["discharge_cycle"].max()) // 2)
    row = bdf[bdf["discharge_cycle"] == sel_cyc].iloc[0]

    sim_cc_ratio = st.slider("CC Charge Ratio", 0.05, 0.90, float(round(row["chg_cc_ratio"], 3)), 0.01)
    sim_cv_dur = st.slider("CV Charge Duration (s)", 1000.0, 10000.0, float(round(row["chg_cv_duration_s"], 1)), 50.0)
    sim_v_mean = st.slider("Mean Discharge Voltage (V)", 3.30, 3.65, float(round(row["dis_voltage_mean"], 3)), 0.005)
    sim_v_drop = st.slider("60s Initial Voltage Drop (V)", 0.10, 0.90, float(round(row["dis_voltage_drop_60s"], 3)), 0.01)
    sim_t_max = st.slider("Peak Discharge Temp (°C)", 25.0, 46.0, float(round(row["dis_temp_max"], 2)), 0.1)

with col_out:
    x_dict = row[features].to_dict()
    x_dict["chg_cc_ratio"] = sim_cc_ratio
    x_dict["chg_cc_ratio_roll5_mean"] = sim_cc_ratio
    x_dict["chg_cv_duration_s"] = sim_cv_dur
    x_dict["chg_cv_duration_s_roll5_mean"] = sim_cv_dur
    x_dict["dis_voltage_mean"] = sim_v_mean
    x_dict["dis_voltage_mean_roll5_mean"] = sim_v_mean
    x_dict["dis_voltage_drop_60s"] = sim_v_drop
    x_dict["dis_voltage_drop_60s_roll5_mean"] = sim_v_drop
    x_dict["dis_temp_max"] = sim_t_max
    x_dict["dis_temp_max_roll5_mean"] = sim_t_max

    x_df = pd.DataFrame([x_dict])[features]
    x_prep = models["soh_prep"].transform(x_df)
    pred_soh = float(np.clip(models["soh_model"].predict(x_prep)[0], 0.0, 110.0))
    pred_cat = "Healthy" if pred_soh >= 80.0 else ("Moderate" if pred_soh >= 70.0 else "Critical")

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Predicted SOH", f"{pred_soh:.2f}%")
    m2.metric("Actual SOH (Cycle)", f"{row['soh_pct']:.2f}%")
    m3.metric("Predicted Category", pred_cat)
    m4.metric("Actual Capacity", f"{row['capacity_ah']:.3f} Ah")

    b_logo = logo_df[logo_df["battery_id"] == sel_batt].sort_values("discharge_cycle")
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=b_logo["discharge_cycle"], y=b_logo["soh_pct"], name="Actual SOH (%)", mode="lines"))
    fig.add_trace(
        go.Scatter(
            x=b_logo["discharge_cycle"],
            y=b_logo[f"oof_soh_{best_soh}"],
            name=f"Out-of-Sample Predicted SOH ({best_soh})",
            mode="lines",
            line=dict(dash="dash"),
        )
    )
    fig.add_trace(
        go.Scatter(x=[sel_cyc], y=[pred_soh], name="Current Input Prediction", mode="markers", marker=dict(size=12, color="red"))
    )
    fig.add_hline(y=70.0, line_dash="dot", line_color="#dc2626", annotation_text="70% EOL")
    fig.update_layout(
        title=f"{sel_batt}: Actual vs Predicted SOH Trajectory (Leave-One-Battery-Out)",
        xaxis_title="Discharge Cycle",
        yaxis_title="SOH (%)",
    )
    st.plotly_chart(fig, width="stretch")

st.subheader("Charging & Maintenance Guidance")
for rec in generate_recommendations(
    soh_pct=pred_soh,
    rul_cycles=None,
    health_state="High Risk (Inspection Required)" if pred_cat == "Critical" else pred_cat,
    dis_temp_max=sim_t_max,
    dis_temp_rise=float(row["dis_temp_rise"]),
    chg_cc_ratio=sim_cc_ratio,
    chg_cv_duration_s=sim_cv_dur,
    dis_voltage_drop_60s=sim_v_drop,
):
    st.markdown(f"- **[{rec['priority']}] {rec['category']}:** {rec['recommendation']}")
