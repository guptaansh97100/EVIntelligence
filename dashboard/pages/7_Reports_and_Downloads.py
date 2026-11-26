"""Page 8: Reports, Batch CSV Prediction Upload, and Artifact Downloads."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import numpy as np
import pandas as pd
import streamlit as st

from dashboard.utils import FIGURES_DIR, HEALTH_LABELS, REPORTS_DIR, apply_ev_theme, load_datasets, load_json_metadata, load_saved_models

st.set_page_config(page_title="Reports & Downloads", page_icon="📥", layout="wide")
apply_ev_theme()

data = load_datasets()
meta = load_json_metadata()
models = load_saved_models()
df = data["modeling"]
features = meta["metrics"]["dataset_summary"]["features"]

st.title("📥 Reports, CSV Batch Inference & Downloads")
st.caption("Page 8: Export Processed Datasets, Evaluation Reports, Figures, and Batch CSV Predictions")

# 1. Batch CSV Upload for Inference (Part 16)
st.subheader("1. Batch CSV Upload & Health Prediction")
st.caption("Upload a CSV containing the 40 leak-free feature columns (or download the sample template below).")
sample_csv = df[["battery_id", "discharge_cycle"] + features].head(10).to_csv(index=False).encode("utf-8")
st.download_button("Download Sample Input CSV Template", data=sample_csv, file_name="sample_battery_features.csv", mime="text/csv")

uploaded = st.file_uploader("Upload Battery Feature CSV", type=["csv"])
if uploaded is not None:
    try:
        up_df = pd.read_csv(uploaded)
        missing_cols = [c for c in features if c not in up_df.columns]
        if missing_cols:
            st.error(f"Uploaded CSV is missing required feature columns: {missing_cols[:8]}...")
        elif len(up_df) == 0:
            st.error("Uploaded CSV has 0 rows.")
        else:
            x_soh = models["soh_prep"].transform(up_df[features])
            x_rul = models["rul_prep"].transform(up_df[features])
            x_clf = models["clf_prep"].transform(up_df[features])
            out = up_df.copy()
            out["predicted_soh_pct"] = np.round(np.clip(models["soh_model"].predict(x_soh), 0.0, 110.0), 2)
            out["predicted_rul_cycles"] = np.round(np.clip(models["rul_model"].predict(x_rul), 0.0, 250.0), 1)
            pred_codes = models["clf_model"].predict(x_clf)
            out["predicted_health_state"] = [HEALTH_LABELS[int(c)] for c in pred_codes]
            st.success(f"Generated predictions for {len(out)} rows.")
            st.dataframe(out[["predicted_soh_pct", "predicted_rul_cycles", "predicted_health_state"] + [c for c in ["battery_id", "discharge_cycle"] if c in out.columns]].head(50), width="stretch", hide_index=True)
            st.download_button(
                "Download Predictions CSV",
                data=out.to_csv(index=False).encode("utf-8"),
                file_name="battery_predictions_output.csv",
                mime="text/csv",
            )
    except Exception as exc:
        st.error(f"Invalid CSV file: {exc}")

st.markdown("---")
# 2. Download Processed CSVs & Reports
col1, col2 = st.columns(2)
with col1:
    st.subheader("2. Download Datasets & Summaries")
    for label, fname, frame in [
        ("Download Modeling Dataset (battery_modeling_dataset.csv)", "battery_modeling_dataset.csv", df),
        ("Download All 34-Cell Operations (cleaned_all_operations.csv)", "cleaned_all_operations.csv", data["all_ops"]),
        ("Download LOGO Out-of-Sample Predictions (logo_oof_predictions.csv)", "logo_oof_predictions.csv", data["logo_oof"]),
    ]:
        st.download_button(label, data=frame.to_csv(index=False).encode("utf-8"), file_name=fname, mime="text/csv")

with col2:
    st.subheader("3. View Technical Markdown Reports")
    report_files = sorted(REPORTS_DIR.glob("*.md"))
    if report_files:
        sel_rep = st.selectbox("Select Report", report_files, format_func=lambda p: p.name)
        st.download_button(
            f"Download {sel_rep.name}",
            data=sel_rep.read_text(encoding="utf-8").encode("utf-8"),
            file_name=sel_rep.name,
            mime="text/markdown",
        )
        with st.expander(f"Preview: {sel_rep.name}", expanded=False):
            st.markdown(sel_rep.read_text(encoding="utf-8"))

st.subheader("4. Download Generated Visualizations")
figs = sorted(FIGURES_DIR.glob("*.png"))
sel_fig = st.selectbox("Select Figure to Download", figs, format_func=lambda p: p.name)
if sel_fig:
    st.download_button(
        f"Download {sel_fig.name}",
        data=sel_fig.read_bytes(),
        file_name=sel_fig.name,
        mime="image/png",
    )
    st.image(str(sel_fig), caption=sel_fig.name, width="stretch")
