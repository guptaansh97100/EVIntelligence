"""Page 5: RUL Prediction — Remaining Cycles to 1.40 Ah EOL & Limitations."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from dashboard.utils import apply_ev_theme, load_datasets, load_json_metadata, load_saved_models

st.set_page_config(page_title="RUL Prediction", page_icon="⏳", layout="wide")
apply_ev_theme()

data = load_datasets()
meta = load_json_metadata()
models = load_saved_models()

df = data["modeling"]
logo_df = data["logo_oof"]
metrics = meta["metrics"]
features = metrics["dataset_summary"]["features"]
best_rul = metrics["best_models"]["rul"]

st.title("⏳ Remaining Useful Life (RUL) Estimation")
st.caption(f"Page 5: Loaded Saved Model (`{best_rul}` + `rul_preprocessor.pkl`) | Validated 1.40 Ah EOL Threshold")

batteries = sorted(df["battery_id"].unique().tolist())
sel_batt = st.selectbox("Select Battery", batteries, index=0)
bdf = df[df["battery_id"] == sel_batt].sort_values("discharge_cycle")
sel_cyc = st.slider("Select Discharge Cycle", 1, int(bdf["discharge_cycle"].max()), max(1, int(bdf["discharge_cycle"].max()) // 2))
row = bdf[bdf["discharge_cycle"] == sel_cyc].iloc[0]

x_df = pd.DataFrame([row[features].to_dict()])[features]
x_prep = models["rul_prep"].transform(x_df)
pred_rul = float(np.clip(models["rul_model"].predict(x_prep)[0], 0.0, 250.0))

actual_rul = f"{row['rul_cycles']:.0f} cycles" if pd.notna(row["rul_cycles"]) else "Censored (min 1.4005 Ah)"
eol_text = f"Cycle {int(row['first_eol_cycle'])}" if pd.notna(row["first_eol_cycle"]) else "Not Crossed (min 1.4005 Ah)"

c1, c2, c3, c4 = st.columns(4)
c1.metric("Estimated RUL", f"{pred_rul:.1f} cycles")
c2.metric("Actual RUL", actual_rul)
c3.metric("EOL Threshold", "1.40 Ah (70% SOH)")
c4.metric("Battery Condition", row["health_state"])

b_logo = logo_df[logo_df["battery_id"] == sel_batt].sort_values("discharge_cycle")
fig = go.Figure()
if b_logo["rul_cycles"].notna().any():
    fig.add_trace(go.Scatter(x=b_logo["discharge_cycle"], y=b_logo["rul_cycles"], name="Actual RUL (cycles)", mode="lines"))
    fig.add_trace(
        go.Scatter(
            x=b_logo["discharge_cycle"],
            y=b_logo[f"oof_rul_{best_rul}"],
            name=f"LOGO Predicted RUL ({best_rul})",
            mode="lines",
            line=dict(dash="dash"),
        )
    )
else:
    fig.add_trace(
        go.Scatter(
            x=b_logo["discharge_cycle"],
            y=b_logo["pred_rul_censored_b0007"],
            name=f"Predicted RUL on B0007 ({best_rul})",
            mode="lines",
            line=dict(dash="dash"),
        )
    )
fig.add_trace(go.Scatter(x=[sel_cyc], y=[pred_rul], name="Selected Cycle Estimate", mode="markers", marker=dict(size=12, color="red")))
fig.update_layout(
    title=f"{sel_batt}: Remaining Useful Life Trajectory (First EOL Crossing: {eol_text})",
    xaxis_title="Discharge Cycle",
    yaxis_title="Remaining Useful Life (Cycles)",
)
st.plotly_chart(fig, width="stretch")

st.warning(
    "**RUL Methodology & Limitations:** Only 3 NASA room-temperature cells (`B0005` EOL=125, `B0006` EOL=109, `B0018` EOL=97) "
    "strictly cross the `1.40 Ah` EOL criterion (468 labeled cycles). `B0007` reaches `1.4005 Ah` at cycle 166 and is kept "
    "unlabeled for ground-truth RUL training. Additionally, `B0006` and `B0018` exhibit temporary capacity recovery bumps "
    "between their first EOL crossing and permanent EOL crossing (cycles 122 and 123)."
)
