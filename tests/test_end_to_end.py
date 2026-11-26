"""Final Phase 9 End-to-End Verification Suite."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import nbformat
import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

from src.preprocessing import FORBIDDEN_LEAKAGE_COLS, get_ml_feature_columns


def test_single_notebook_executed() -> None:
    nbs = list(Path("notebooks").glob("*.ipynb"))
    assert len(nbs) == 1 and nbs[0].name == "EV_Battery_Health_Prediction.ipynb", f"Notebooks: {nbs}"
    nb = nbformat.read(nbs[0], as_version=4)
    code_cells = [c for c in nb.cells if c.cell_type == "code"]
    assert len(code_cells) >= 10
    assert all(c.execution_count is not None for c in code_cells), "Unexecuted code cell found!"


def test_models_metrics_results() -> None:
    df = pd.read_csv("data/processed/battery_modeling_dataset.csv")
    feats = get_ml_feature_columns()
    assert len(df) == 636
    assert len(feats) == 40
    assert not (set(feats) & FORBIDDEN_LEAKAGE_COLS)

    sample = df[feats].head(5)
    for name in ("soh", "rul", "classification"):
        model = joblib.load(f"models/{name}_model.pkl")
        prep = joblib.load(f"models/{name}_preprocessor.pkl")
        preds = model.predict(prep.transform(sample))
        assert len(preds) == 5 and np.all(np.isfinite(preds))

    assert len(list(Path("results/graphs").glob("*.png"))) == 11
    assert len(list(Path("results/tables").glob("*.csv"))) >= 12
    assert Path("results/metrics/notebook_summary_metrics.json").exists()


def test_consolidated_pdf() -> None:
    pdfs = list(Path("reports").rglob("*.pdf"))
    assert len(pdfs) == 1 and pdfs[0] == Path("reports/EV_Battery_Health_Prediction_Final_Report.pdf"), f"PDFs: {pdfs}"
    raw = pdfs[0].read_bytes()
    assert raw.startswith(b"%PDF") and len(raw) > 200_000
    shots = list(Path("screenshots").glob("*.png"))
    assert len(shots) == 7 and all(s.stat().st_size > 50_000 for s in shots), f"Invalid screenshots: {shots}"


def test_streamlit_app_7_pages() -> None:
    app_path = str(Path("app.py").resolve())
    at = AppTest.from_file(app_path, default_timeout=30)
    at.run()
    assert not at.exception, f"Home error: {at.exception}"
    for p in [
        "SOH Prediction",
        "RUL Estimation",
        "Battery Health Classification",
        "Battery Analytics",
        "Model Performance",
        "About Project",
    ]:
        at.sidebar.radio[0].set_value(p).run()
        assert not at.exception, f"{p} error: {at.exception}"


if __name__ == "__main__":
    test_single_notebook_executed()
    test_models_metrics_results()
    test_consolidated_pdf()
    test_streamlit_app_7_pages()
    print("FINAL_VERIFICATION_ALL_PASSED")
