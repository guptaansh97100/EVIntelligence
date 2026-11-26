"""EV Battery Health Monitor — Streamlit Web Application (Part B).

Loads pre-trained Scikit-learn models, preprocessing pipelines, metrics,
and processed datasets exported by notebooks/EV_Battery_Health_Prediction.ipynb.
Does NOT retrain models on startup.
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.recommendations import generate_recommendations

st.set_page_config(
    page_title="EV Battery Health Monitor",
    page_icon="🔋",
    layout="wide",
)

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data" / "processed"
MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"

HEALTH_LABELS = ["Healthy", "Moderate", "Critical"]
RISK_COLORS = {
    "Healthy": "#16a34a",
    "Moderate": "#d97706",
    "Critical": "#dc2626",
}


@st.cache_data
def load_app_data() -> dict:
    df = pd.read_csv(DATA_DIR / "battery_modeling_dataset.csv")
    ts = pd.read_csv(DATA_DIR / "sensor_timeseries.csv")
    logo_oof = pd.read_csv(DATA_DIR / "logo_oof_predictions.csv")
    with open(DATA_DIR / "cleaning_stats.json", "r", encoding="utf-8") as fp:
        cleaning = json.load(fp)
    with open(MODELS_DIR / "model_metrics.json", "r", encoding="utf-8") as fp:
        full_metrics = json.load(fp)
    with open(RESULTS_DIR / "metrics" / "notebook_summary_metrics.json", "r", encoding="utf-8") as fp:
        nb_metrics = json.load(fp)
    return {
        "df": df,
        "ts": ts,
        "logo_oof": logo_oof,
        "cleaning": cleaning,
        "full_metrics": full_metrics,
        "nb_metrics": nb_metrics,
    }


@st.cache_resource
def load_notebook_models() -> dict:
    return {
        "soh_model": joblib.load(MODELS_DIR / "soh_model.pkl"),
        "soh_prep": joblib.load(MODELS_DIR / "soh_preprocessor.pkl"),
        "rul_model": joblib.load(MODELS_DIR / "rul_model.pkl"),
        "rul_prep": joblib.load(MODELS_DIR / "rul_preprocessor.pkl"),
        "clf_model": joblib.load(MODELS_DIR / "classification_model.pkl"),
        "clf_prep": joblib.load(MODELS_DIR / "classification_preprocessor.pkl"),
    }


bundle = load_app_data()
models = load_notebook_models()
df = bundle["df"]
ts = bundle["ts"]
logo_oof = bundle["logo_oof"]
cleaning = bundle["cleaning"]
full_metrics = bundle["full_metrics"]
nb_metrics = bundle["nb_metrics"]
FEATURES = nb_metrics["features"]

PAGE_NAMES = [
    "Home Dashboard",
    "SOH Prediction",
    "RUL Estimation",
    "Battery Health Classification",
    "Battery Analytics",
    "Model Performance",
    "About Project",
]
qp_page = st.query_params.get("page", "Home Dashboard")
default_page_idx = PAGE_NAMES.index(qp_page) if qp_page in PAGE_NAMES else 0

st.sidebar.title("🔋 EV Battery Health Monitor")
page = st.sidebar.radio(
    "Navigation",
    PAGE_NAMES,
    index=default_page_idx,
)
st.sidebar.markdown("---")
st.sidebar.caption(
    "Models & preprocessors loaded from `models/*.pkl` trained in "
    "`notebooks/EV_Battery_Health_Prediction.ipynb`."
)


def _health_from_soh(soh: float) -> str:
    if soh >= 80.0:
        return "Healthy"
    if soh >= 70.0:
        return "Moderate"
    return "Critical"


# =============================================================================
# PAGE 1: HOME DASHBOARD
# =============================================================================
if page == "Home Dashboard":
    st.title("🔋 EV Battery Health Monitor — Home Dashboard")
    st.caption("NASA PCoE Lithium-Ion Battery Aging Dataset | Verified Telemetry & Health Overview")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Battery Cells (NASA)", f"{cleaning['raw_unique_batteries']} (4 Benchmark)")
    c2.metric("Total Operational Records", f"{cleaning['raw_total_operations']:,} ({len(df)} Clean Cycles)")
    c3.metric("Average SOH (Benchmark)", f"{df['soh_pct'].mean():.2f}%")
    c4.metric("Average Capacity (Benchmark)", f"{df['capacity_ah'].mean():.3f} Ah")

    col_a, col_b = st.columns([1.45, 1])
    with col_a:
        fig_deg = px.line(
            df,
            x="discharge_cycle",
            y="soh_pct",
            color="battery_id",
            title="Battery SOH (%) Degradation Trends Across Benchmark Cells",
            labels={"discharge_cycle": "Discharge Cycle", "soh_pct": "SOH (%)", "battery_id": "Battery ID"},
        )
        fig_deg.add_hline(y=80.0, line_dash="dot", line_color="#d97706", annotation_text="80% Moderate")
        fig_deg.add_hline(y=70.0, line_dash="dash", line_color="#dc2626", annotation_text="70% Critical / 1.40 Ah EOL")
        st.plotly_chart(fig_deg, width="stretch")

    with col_b:
        dist = df["health_state"].value_counts().reset_index()
        dist.columns = ["Health Category", "Cycles"]
        fig_pie = px.pie(
            dist,
            names="Health Category",
            values="Cycles",
            color="Health Category",
            color_discrete_map=RISK_COLORS,
            hole=0.4,
            title="Derived Health Category Distribution (N = 636 Cycles)",
        )
        st.plotly_chart(fig_pie, width="stretch")

    st.subheader("Benchmark Cell Summary")
    latest = df.sort_values("discharge_cycle").groupby("battery_id").tail(1)
    tbl = latest[["battery_id", "discharge_cycle", "capacity_ah", "soh_pct", "first_eol_cycle", "health_state"]].copy()
    tbl.columns = ["Battery ID", "Cycles", "Latest Capacity (Ah)", "Latest SOH (%)", "First EOL Cycle (<=1.40 Ah)", "Latest Health State"]
    tbl["First EOL Cycle (<=1.40 Ah)"] = tbl["First EOL Cycle (<=1.40 Ah)"].apply(
        lambda x: str(int(x)) if pd.notna(x) else "Not Reached (min 1.4005 Ah)"
    )
    st.dataframe(tbl, width="stretch", hide_index=True)

# =============================================================================
# PAGE 2: SOH PREDICTION
# =============================================================================
elif page == "SOH Prediction":
    st.title("⚡ State of Health (SOH) Prediction")
    best_soh = nb_metrics["best_models"]["soh"]
    st.caption(f"Loaded Notebook Model: `{best_soh}` (`soh_model.pkl` + `soh_preprocessor.pkl`)")

    col_in, col_out = st.columns([1, 1.7])
    with col_in:
        sel_batt = st.selectbox("Select Battery ID", sorted(df["battery_id"].unique()))
        bdf = df[df["battery_id"] == sel_batt].sort_values("discharge_cycle")
        sel_cyc = st.slider("Discharge Cycle", 1, int(bdf["discharge_cycle"].max()), int(bdf["discharge_cycle"].max()) // 2)
        row = bdf[bdf["discharge_cycle"] == sel_cyc].iloc[0]

        st.markdown("**Adjust Sensor / Charging Telemetry**")
        cc_ratio = st.slider("CC Charge Phase Ratio", 0.05, 0.90, float(round(row["chg_cc_ratio"], 3)), 0.01)
        cv_dur = st.slider("CV Charge Duration (s)", 1000.0, 10000.0, float(round(row["chg_cv_duration_s"], 1)), 50.0)
        v_mean = st.slider("Mean Discharge Voltage (V)", 3.35, 3.65, float(round(row["dis_voltage_mean"], 3)), 0.005)
        v_drop = st.slider("60s Initial Voltage Drop (V)", 0.10, 0.90, float(round(row["dis_voltage_drop_60s"], 3)), 0.01)
        t_max = st.slider("Peak Discharge Temperature (°C)", 25.0, 46.0, float(round(row["dis_temp_max"], 2)), 0.1)

    with col_out:
        x_in = row[FEATURES].to_dict()
        x_in["chg_cc_ratio"] = cc_ratio
        x_in["chg_cc_ratio_roll5_mean"] = cc_ratio
        x_in["chg_cv_duration_s"] = cv_dur
        x_in["chg_cv_duration_s_roll5_mean"] = cv_dur
        x_in["dis_voltage_mean"] = v_mean
        x_in["dis_voltage_mean_roll5_mean"] = v_mean
        x_in["dis_voltage_drop_60s"] = v_drop
        x_in["dis_voltage_drop_60s_roll5_mean"] = v_drop
        x_in["dis_temp_max"] = t_max
        x_in["dis_temp_max_roll5_mean"] = t_max

        x_df = pd.DataFrame([x_in])[FEATURES]
        pred_soh = float(np.clip(models["soh_model"].predict(models["soh_prep"].transform(x_df))[0], 0.0, 110.0))
        pred_cat = _health_from_soh(pred_soh)

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Predicted SOH", f"{pred_soh:.2f}%")
        m2.metric("Actual SOH (Cycle)", f"{row['soh_pct']:.2f}%")
        m3.metric("Health Category", pred_cat)
        m4.metric("Model Used", best_soh)

        b_logo = logo_oof[logo_oof["battery_id"] == sel_batt].sort_values("discharge_cycle")
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=b_logo["discharge_cycle"], y=b_logo["soh_pct"], name="Actual SOH (%)"))
        fig.add_trace(go.Scatter(x=b_logo["discharge_cycle"], y=b_logo[f"oof_soh_{best_soh}"], name=f"Out-of-Sample Predicted ({best_soh})", line=dict(dash="dash")))
        fig.add_trace(go.Scatter(x=[sel_cyc], y=[pred_soh], name="Current Input Prediction", mode="markers", marker=dict(size=12, color="red")))
        fig.update_layout(title=f"{sel_batt}: Actual vs Out-of-Sample Predicted SOH", xaxis_title="Discharge Cycle", yaxis_title="SOH (%)")
        st.plotly_chart(fig, width="stretch")

        st.info(
            f"**Prediction Explanation:** `{best_soh}` estimates SOH strictly from 40 charging/discharge telemetry signatures "
            f"(e.g., CC ratio `{cc_ratio:.2f}`, CV duration `{cv_dur:.0f} s`, mean voltage `{v_mean:.3f} V`, 60s sag `{v_drop:.3f} V`, "
            f"peak temp `{t_max:.1f}°C`) without using measured capacity or discharge duration."
        )
        for rec in generate_recommendations(
            soh_pct=pred_soh,
            rul_cycles=None,
            health_state="High Risk (Inspection Required)" if pred_cat == "Critical" else pred_cat,
            dis_temp_max=t_max,
            dis_temp_rise=float(row["dis_temp_rise"]),
            chg_cc_ratio=cc_ratio,
            chg_cv_duration_s=cv_dur,
            dis_voltage_drop_60s=v_drop,
        ):
            st.markdown(f"- **[{rec['priority']}] {rec['category']}:** {rec['recommendation']}")

# =============================================================================
# PAGE 3: RUL ESTIMATION
# =============================================================================
elif page == "RUL Estimation":
    st.title("⏳ Remaining Useful Life (RUL) Estimation")
    best_rul = nb_metrics["best_models"]["rul"]
    st.caption(f"Loaded Notebook Model: `{best_rul}` (`rul_model.pkl` + `rul_preprocessor.pkl`) | EOL Threshold: 1.40 Ah (70% SOH)")

    sel_batt = st.selectbox("Select Battery ID", sorted(df["battery_id"].unique()))
    bdf = df[df["battery_id"] == sel_batt].sort_values("discharge_cycle")
    sel_cyc = st.slider("Select Cycle", 1, int(bdf["discharge_cycle"].max()), max(1, int(bdf["discharge_cycle"].max()) // 2))
    row = bdf[bdf["discharge_cycle"] == sel_cyc].iloc[0]

    x_df = pd.DataFrame([row[FEATURES].to_dict()])[FEATURES]
    pred_rul = float(np.clip(models["rul_model"].predict(models["rul_prep"].transform(x_df))[0], 0.0, 250.0))
    actual_rul = f"{row['rul_cycles']:.0f} cycles" if pd.notna(row["rul_cycles"]) else "Not Labeled (min 1.4005 Ah)"
    eol_txt = f"Cycle {int(row['first_eol_cycle'])}" if pd.notna(row["first_eol_cycle"]) else "Not Reached (min 1.4005 Ah)"

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Estimated RUL", f"{pred_rul:.1f} cycles")
    c2.metric("Actual Remaining Cycles", actual_rul)
    c3.metric("First EOL Crossing", eol_txt)
    c4.metric("Model Used", best_rul)

    b_logo = logo_oof[logo_oof["battery_id"] == sel_batt].sort_values("discharge_cycle")
    fig = go.Figure()
    if b_logo["rul_cycles"].notna().any():
        fig.add_trace(go.Scatter(x=b_logo["discharge_cycle"], y=b_logo["rul_cycles"], name="Actual RUL (cycles)"))
        fig.add_trace(go.Scatter(x=b_logo["discharge_cycle"], y=b_logo[f"oof_rul_{best_rul}"], name=f"LOGO Predicted RUL ({best_rul})", line=dict(dash="dash")))
    else:
        fig.add_trace(go.Scatter(x=b_logo["discharge_cycle"], y=b_logo["pred_rul_censored_b0007"], name=f"Predicted RUL on B0007 ({best_rul})", line=dict(dash="dash")))
    fig.add_trace(go.Scatter(x=[sel_cyc], y=[pred_rul], name="Selected Cycle Estimate", mode="markers", marker=dict(size=12, color="red")))
    fig.update_layout(title=f"{sel_batt}: RUL Trajectory (1.40 Ah EOL Threshold)", xaxis_title="Discharge Cycle", yaxis_title="Remaining Cycles")
    st.plotly_chart(fig, width="stretch")

    st.warning(
        "**RUL Limitation Notice:** Validated 1.40 Ah EOL crossings exist for only 3 complete cells (`B0005` EOL=125, `B0006` EOL=109, "
        "`B0018` EOL=97; 468 labeled cycles). `B0007` reaches `1.4005 Ah` and is right-censored (not used for RUL ground-truth training)."
    )

# =============================================================================
# PAGE 4: BATTERY HEALTH CLASSIFICATION
# =============================================================================
elif page == "Battery Health Classification":
    st.title("🛡️ Battery Health-State Classification")
    best_clf = nb_metrics["best_models"]["classification"]
    st.caption(f"Loaded Notebook Model: `{best_clf}` (`classification_model.pkl` + `classification_preprocessor.pkl`)")

    st.info("Health classes (`Healthy >=80%`, `Moderate 70-80%`, `Critical <70%`) reflect SOH capacity states, not catastrophic cell failure probabilities.")

    sel_batt = st.selectbox("Select Battery", sorted(df["battery_id"].unique()), key="clf_b")
    bdf = df[df["battery_id"] == sel_batt].sort_values("discharge_cycle")
    sel_cyc = st.slider("Select Cycle", 1, int(bdf["discharge_cycle"].max()), max(1, int(bdf["discharge_cycle"].max()) - 10), key="clf_c")
    row = bdf[bdf["discharge_cycle"] == sel_cyc].iloc[0]

    x_df = pd.DataFrame([row[FEATURES].to_dict()])[FEATURES]
    probs = models["clf_model"].predict_proba(models["clf_prep"].transform(x_df))[0]
    pred_idx = int(np.argmax(probs))
    pred_label = HEALTH_LABELS[pred_idx]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Predicted Category", pred_label)
    c2.metric("Actual Category", row["health_state"])
    c3.metric("Actual SOH / Capacity", f"{row['soh_pct']:.1f}% ({row['capacity_ah']:.3f} Ah)")
    c4.metric("Model Used", best_clf)

    col1, col2 = st.columns(2)
    with col1:
        prob_df = pd.DataFrame({"Health Category": HEALTH_LABELS, "Probability": probs})
        fig_p = px.bar(prob_df, x="Health Category", y="Probability", color="Health Category", color_discrete_map=RISK_COLORS, title="Predicted Class Probabilities")
        fig_p.update_yaxes(range=[0, 1])
        st.plotly_chart(fig_p, width="stretch")

    with col2:
        counts = df.groupby(["battery_id", "health_state"]).size().reset_index(name="cycles")
        fig_c = px.bar(counts, x="battery_id", y="cycles", color="health_state", color_discrete_map=RISK_COLORS, barmode="stack", title="Dataset Class Counts by Battery")
        st.plotly_chart(fig_c, width="stretch")

    st.write(f"**Explanation:** `{best_clf}` aggregates 200 decision trees via majority voting using charging CC/CV shifts, early voltage sag, and thermal indicators.")

# =============================================================================
# PAGE 5: BATTERY ANALYTICS
# =============================================================================
elif page == "Battery Analytics":
    st.title("📊 Battery Analytics & Time-Series Trends")
    sel_batts = st.multiselect("Select Batteries", sorted(df["battery_id"].unique()), default=sorted(df["battery_id"].unique()))
    if not sel_batts:
        sel_batts = sorted(df["battery_id"].unique())
    sub = df[df["battery_id"].isin(sel_batts)]
    sub_ts = ts[ts["battery_id"].isin(sel_batts)]

    r1c1, r1c2 = st.columns(2)
    with r1c1:
        fig_cap = px.line(sub, x="discharge_cycle", y="capacity_ah", color="battery_id", title="Capacity Degradation (Ah)")
        fig_cap.add_hline(y=1.40, line_dash="dash", line_color="#dc2626", annotation_text="1.40 Ah EOL")
        st.plotly_chart(fig_cap, width="stretch")
    with r1c2:
        fig_soh = px.line(sub, x="discharge_cycle", y="soh_pct", color="battery_id", title="SOH (%) Trend")
        st.plotly_chart(fig_soh, width="stretch")

    r2c1, r2c2 = st.columns(2)
    with r2c1:
        fig_v = px.line(sub, x="discharge_cycle", y="dis_voltage_mean", color="battery_id", title="Mean Discharge Voltage Trend (V)")
        st.plotly_chart(fig_v, width="stretch")
    with r2c2:
        fig_i = px.line(sub, x="discharge_cycle", y="dis_current_mean", color="battery_id", title="Mean Discharge Current Trend (A)")
        st.plotly_chart(fig_i, width="stretch")

    r3c1, r3c2 = st.columns(2)
    with r3c1:
        fig_t = px.line(sub, x="discharge_cycle", y="dis_temp_max", color="battery_id", title="Peak Discharge Temperature Trend (°C)")
        st.plotly_chart(fig_t, width="stretch")
    with r3c2:
        fig_cc = px.scatter(sub, x="chg_cc_duration_s", y="capacity_ah", color="battery_id", opacity=0.75, title="CC Charge Duration vs Capacity")
        st.plotly_chart(fig_cc, width="stretch")

    fig_soc = px.histogram(sub_ts, x="relative_soc_pct", color="battery_id", barmode="overlay", opacity=0.55, nbins=25, title="Within-Cycle Relative SOC Proxy Distribution (%)")
    st.plotly_chart(fig_soc, width="stretch")

# =============================================================================
# PAGE 6: MODEL PERFORMANCE
# =============================================================================
elif page == "Model Performance":
    st.title("📈 Model Performance, Evaluation & Error Analysis")
    val_mode = st.radio("Validation View", ["Leave-One-Battery-Out (LOGO)", "Time-Based Future Split"], horizontal=True)

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("SOH Regression Comparison")
        soh_tbl = pd.DataFrame(nb_metrics["soh_logo"] if val_mode.startswith("Leave") else nb_metrics["soh_time"])
        st.dataframe(soh_tbl, width="stretch", hide_index=True)
    with c2:
        st.subheader("RUL Regression Comparison")
        rul_tbl = pd.DataFrame(nb_metrics["rul_logo"] if val_mode.startswith("Leave") else nb_metrics["rul_time"])
        st.dataframe(rul_tbl, width="stretch", hide_index=True)

    st.subheader("Classification Model Comparison")
    clf_tbl = pd.DataFrame(nb_metrics["clf_logo"] if val_mode.startswith("Leave") else nb_metrics["clf_time"])
    st.dataframe(clf_tbl, width="stretch", hide_index=True)

    val_key = "logo_validation" if val_mode.startswith("Leave") else "time_based_validation"
    best_clf = nb_metrics["best_models"]["classification"]
    p1, p2 = st.columns(2)
    with p1:
        cm = np.array(full_metrics[val_key]["risk"][best_clf]["confusion_matrix"])
        fig_cm = px.imshow(cm, text_auto=True, x=HEALTH_LABELS, y=HEALTH_LABELS, color_continuous_scale="Blues", title=f"Confusion Matrix — {best_clf}")
        st.plotly_chart(fig_cm, width="stretch")
    with p2:
        fi_df = pd.read_csv(RESULTS_DIR / "tables" / "feature_importance_soh.csv").head(12).iloc[::-1]
        fig_fi = px.bar(fi_df, x="Importance", y="Feature", orientation="h", title="Top 12 SOH Feature Importances (Random Forest)")
        st.plotly_chart(fig_fi, width="stretch")

    st.subheader("Error Analysis Summary (LOGO Out-of-Sample)")
    e1, e2 = st.columns(2)
    with e1:
        st.markdown("**SOH Absolute Error (%) by Battery**")
        st.dataframe(pd.read_csv(RESULTS_DIR / "tables" / "soh_error_by_battery.csv"), width="stretch", hide_index=True)
    with e2:
        st.markdown("**RUL Absolute Error (Cycles) by Battery**")
        st.dataframe(pd.read_csv(RESULTS_DIR / "tables" / "rul_error_by_battery.csv"), width="stretch", hide_index=True)

# =============================================================================
# PAGE 7: ABOUT PROJECT
# =============================================================================
elif page == "About Project":
    st.title("ℹ️ About Project — Electric Vehicle Battery Health Prediction")
    st.markdown(
        """
        ### Project Overview
        This project predicts Lithium-Ion battery **State of Health (SOH)**, estimates **Remaining Useful Life (RUL)**
        against the validated **1.40 Ah (70% SOH)** End-of-Life criterion, and classifies health states (**Healthy**,
        **Moderate**, **Critical**) using the **NASA Ames PCoE Lithium-Ion Battery Aging Dataset**.

        ### Technology Stack
        - **Data & ML:** Python 3.10, Pandas, NumPy, SciPy, Scikit-learn (`LinearRegression`, `LogisticRegression`, `DecisionTree`, `RandomForest`, `ColumnTransformer`, `Pipeline`)
        - **Visualization & UI:** Matplotlib, Seaborn, Plotly, Streamlit, Joblib
        - **Notebook & Report:** `notebooks/EV_Battery_Health_Prediction.ipynb` + Consolidated PDF Report (`reports/EV_Battery_Health_Prediction_Final_Report.pdf`)

        ### Honest Dataset Limitations
        1. **Laboratory Conditions:** Constant 24°C chamber and fixed CC-CV / 2A load profiles rather than real EV driving cycles.
        2. **Unsupported Vehicle Attributes:** `Vehicle ID`, `Driving Distance`, `Fast-Charging Frequency`, and real BMS `SOC` are absent from the NASA dataset and never fabricated.
        3. **Limited Run-to-Failure History:** Only 3 cells (`B0005`, `B0006`, `B0018`) strictly cross `1.40 Ah` EOL under uniform testing (`B0007` reaches `1.4005 Ah`).
        4. **Health States vs Catastrophic Failure:** Classification labels reflect capacity-based health thresholds rather than failure probabilities.
        """
    )
