"""Page 6: Health-State Classification — Healthy / Moderate / Critical."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from dashboard.utils import HEALTH_LABELS, RISK_COLORS, apply_ev_theme, load_datasets, load_json_metadata, load_saved_models

st.set_page_config(page_title="Health-State Classification", page_icon="🛡️", layout="wide")
apply_ev_theme()

data = load_datasets()
meta = load_json_metadata()
models = load_saved_models()

df = data["modeling"]
logo_df = data["logo_oof"]
metrics = meta["metrics"]
features = metrics["dataset_summary"]["features"]
best_clf = metrics["best_models"]["risk"]

st.title("🛡️ Battery Health-State Classification")
st.caption(
    f"Page 6: Loaded Saved Model (`{best_clf}` + `classification_preprocessor.pkl`) | "
    "Derived SOH Bands (Healthy >=80%, Moderate 70–80%, Critical <70%)"
)

st.info(
    "Note: These categories represent capacity-based **battery health states**, not real-world catastrophic failure probabilities."
)

c1, c2, c3 = st.columns(3)
c1.metric("Healthy Cycles (>=80% SOH)", int((df["health_state"] == "Healthy").sum()))
c2.metric("Moderate Cycles (70–80% SOH)", int((df["health_state"] == "Moderate").sum()))
c3.metric("Critical Cycles (<70% SOH)", int((df["health_state"] == "Critical").sum()))

col1, col2 = st.columns(2)
with col1:
    counts = df.groupby(["battery_id", "health_state"]).size().reset_index(name="cycles")
    fig_bar = px.bar(
        counts,
        x="battery_id",
        y="cycles",
        color="health_state",
        color_discrete_map=RISK_COLORS,
        barmode="stack",
        title="Health-State Class Distribution Across Batteries",
        labels={"battery_id": "Battery ID", "cycles": "Discharge Cycles"},
    )
    st.plotly_chart(fig_bar, width="stretch")

with col2:
    # Live probability prediction for selected battery cycle
    st.subheader("Inspect Single-Cycle Classification Probabilities")
    b_pick = st.selectbox("Battery", sorted(df["battery_id"].unique()), key="clf_batt")
    bdf = df[df["battery_id"] == b_pick].sort_values("discharge_cycle")
    c_pick = st.slider("Cycle", 1, int(bdf["discharge_cycle"].max()), int(bdf["discharge_cycle"].max()) - 5, key="clf_cyc")
    row = bdf[bdf["discharge_cycle"] == c_pick].iloc[0]

    x_df = pd.DataFrame([row[features].to_dict()])[features]
    x_prep = models["clf_prep"].transform(x_df)
    probs = models["clf_model"].predict_proba(x_prep)[0]
    pred_idx = int(np.argmax(probs))

    st.write(f"**Actual Class:** `{row['health_state']}` (SOH `{row['soh_pct']:.2f}%`) | **Predicted:** `{HEALTH_LABELS[pred_idx]}`")
    prob_df = pd.DataFrame({"Health State": HEALTH_LABELS, "Probability": probs})
    fig_prob = px.bar(
        prob_df, x="Health State", y="Probability", color="Health State", color_discrete_map=RISK_COLORS,
        title=f"{b_pick} Cycle {c_pick} Predicted Class Probabilities",
    )
    fig_prob.update_yaxes(range=[0, 1])
    st.plotly_chart(fig_prob, width="stretch")

st.subheader("Critical Health-State Cycles (Inspection Queue)")
crit_df = df[df["health_state"] == "Critical"][
    ["battery_id", "discharge_cycle", "timestamp", "capacity_ah", "soh_pct", "dis_temp_max", "chg_cc_ratio"]
]
st.dataframe(crit_df, width="stretch", hide_index=True)
