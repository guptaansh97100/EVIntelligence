"""Shared data, model, and styling utilities for the EV Battery Health Analytics Dashboard."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data" / "processed"
MODELS_DIR = ROOT_DIR / "models"
REPORTS_DIR = ROOT_DIR / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

HEALTH_LABELS = ["Healthy", "Moderate", "Critical"]
RISK_COLORS = {
    "Healthy": "#16a34a",
    "Moderate": "#d97706",
    "Critical": "#dc2626",
}


def apply_ev_theme() -> None:
    """Apply clean automotive/EV styling across pages."""
    st.markdown(
        """
        <style>
        .stMetric {
            background-color: rgba(37, 99, 235, 0.06);
            border: 1px solid rgba(37, 99, 235, 0.18);
            border-radius: 10px;
            padding: 10px 14px;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_data
def load_datasets() -> dict[str, pd.DataFrame]:
    return {
        "modeling": pd.read_csv(DATA_DIR / "battery_modeling_dataset.csv"),
        "all_ops": pd.read_csv(DATA_DIR / "cleaned_all_operations.csv"),
        "all_valid_dis": pd.read_csv(DATA_DIR / "cleaned_all_valid_discharges.csv"),
        "timeseries": pd.read_csv(DATA_DIR / "sensor_timeseries.csv"),
        "logo_oof": pd.read_csv(DATA_DIR / "logo_oof_predictions.csv"),
        "time_soh": pd.read_csv(DATA_DIR / "time_split_soh_predictions.csv"),
        "time_rul": pd.read_csv(DATA_DIR / "time_split_rul_predictions.csv"),
        "time_risk": pd.read_csv(DATA_DIR / "time_split_risk_predictions.csv"),
    }


@st.cache_data
def load_json_metadata() -> dict:
    with open(MODELS_DIR / "model_metrics.json", "r", encoding="utf-8") as fp:
        metrics = json.load(fp)
    with open(DATA_DIR / "cleaning_stats.json", "r", encoding="utf-8") as fp:
        cleaning = json.load(fp)
    with open(DATA_DIR / "eda_stats.json", "r", encoding="utf-8") as fp:
        eda = json.load(fp)
    return {"metrics": metrics, "cleaning": cleaning, "eda": eda}


@st.cache_resource
def load_saved_models() -> dict:
    return {
        "soh_model": joblib.load(MODELS_DIR / "soh_model.pkl"),
        "soh_prep": joblib.load(MODELS_DIR / "soh_preprocessor.pkl"),
        "rul_model": joblib.load(MODELS_DIR / "rul_model.pkl"),
        "rul_prep": joblib.load(MODELS_DIR / "rul_preprocessor.pkl"),
        "clf_model": joblib.load(MODELS_DIR / "classification_model.pkl"),
        "clf_prep": joblib.load(MODELS_DIR / "classification_preprocessor.pkl"),
    }
