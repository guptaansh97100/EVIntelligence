"""Page 7: Model Performance — Regression & Classification Comparison, Confusion Matrix & Feature Importance."""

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

from dashboard.utils import HEALTH_LABELS, apply_ev_theme, load_datasets, load_json_metadata

st.set_page_config(page_title="Model Performance", page_icon="📈", layout="wide")
apply_ev_theme()

data = load_datasets()
meta = load_json_metadata()
metrics = meta["metrics"]
logo_df = data["logo_oof"]
time_soh = data["time_soh"]
time_rul = data["time_rul"]

st.title("📈 Model Performance & Evaluation")
st.caption("Page 7: Verified Out-of-Sample Regression & Classification Metrics (Zero Fabricated Numbers)")

val_choice = st.radio(
    "Select Validation Protocol",
    ["Leave-One-Battery-Out (LOGO)", "Time-Based Future Split"],
    horizontal=True,
)
val_key = "logo_validation" if val_choice.startswith("Leave") else "time_based_validation"
st.info(metrics[val_key]["description"])

col1, col2 = st.columns(2)
with col1:
    st.subheader("1. SOH Regression Comparison")
    soh_tbl = pd.DataFrame(
        [
            {"Model": k, "MAE (%)": v["mae"], "MSE": v["mse"], "RMSE (%)": v["rmse"], "MAPE (%)": v["mape_pct"], "R²": v["r2"]}
            for k, v in metrics[val_key]["soh"].items()
        ]
    )
    st.dataframe(soh_tbl, width="stretch", hide_index=True)

with col2:
    st.subheader("2. RUL Regression Comparison (B0005, B0006, B0018)")
    rul_tbl = pd.DataFrame(
        [
            {"Model": k, "MAE (cyc)": v["mae"], "MSE": v["mse"], "RMSE (cyc)": v["rmse"], "MAPE (RUL>0 %)": v["mape_pct"], "R²": v["r2"]}
            for k, v in metrics[val_key]["rul"].items()
        ]
    )
    st.dataframe(rul_tbl, width="stretch", hide_index=True)

st.subheader("3. Health-State Classification Comparison")
clf_tbl = pd.DataFrame(
    [
        {
            "Model": k,
            "Accuracy": v["accuracy"],
            "Macro Precision": v["precision_macro"],
            "Macro Recall": v["recall_macro"],
            "Macro F1": v["f1_macro"],
            "Weighted F1": v["f1_weighted"],
        }
        for k, v in metrics[val_key]["risk"].items()
    ]
)
st.dataframe(clf_tbl, width="stretch", hide_index=True)

best_soh = metrics["best_models"]["soh"]
best_rul = metrics["best_models"]["rul"]
best_clf = metrics["best_models"]["risk"]

p1, p2 = st.columns(2)
with p1:
    if val_key == "logo_validation":
        fig_avp = px.scatter(
            logo_df, x="soh_pct", y=f"oof_soh_{best_soh}", color="battery_id",
            title=f"Actual vs Predicted SOH ({best_soh} — LOGO)",
            labels={"soh_pct": "Actual SOH (%)", f"oof_soh_{best_soh}": "Predicted SOH (%)"},
        )
        mn, mx = float(logo_df["soh_pct"].min()), float(logo_df["soh_pct"].max())
    else:
        fig_avp = px.scatter(
            time_soh, x="soh_pct", y=f"pred_soh_{best_soh}", color="battery_id",
            title=f"Actual vs Predicted SOH ({best_soh} — Time Split 80/20)",
            labels={"soh_pct": "Actual SOH (%)", f"pred_soh_{best_soh}": "Predicted SOH (%)"},
        )
        mn, mx = float(time_soh["soh_pct"].min()), float(time_soh["soh_pct"].max())
    fig_avp.add_trace(go.Scatter(x=[mn, mx], y=[mn, mx], mode="lines", name="Ideal y=x", line=dict(dash="dash", color="gray")))
    st.plotly_chart(fig_avp, width="stretch")

with p2:
    cm = np.array(metrics[val_key]["risk"][best_clf]["confusion_matrix"])
    fig_cm = px.imshow(
        cm,
        text_auto=True,
        x=HEALTH_LABELS,
        y=HEALTH_LABELS,
        color_continuous_scale="Blues",
        title=f"Confusion Matrix — {best_clf} ({val_choice})",
        labels=dict(x="Predicted Label", y="Actual Label", color="Count"),
    )
    st.plotly_chart(fig_cm, width="stretch")

st.subheader("4. Top 15 Feature Importances (Random Forest)")
fi_task = st.selectbox("Task", ["soh", "rul", "risk"], format_func=lambda k: {"soh": "SOH Regression", "rul": "RUL Regression", "risk": "Health-State Classification"}[k])
fi_df = pd.DataFrame(metrics["feature_importances"][fi_task]).head(15).iloc[::-1]
fig_fi = px.bar(fi_df, x="importance", y="feature", orientation="h", title=f"Top 15 Predictors ({fi_task.upper()})")
st.plotly_chart(fig_fi, width="stretch")
