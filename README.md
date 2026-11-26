# Electric Vehicle Battery Health Prediction Using Machine Learning

Complete, reproducible, college-level Machine Learning project built on the **NASA Ames PCoE Lithium-Ion Battery Aging Dataset** (`34` cells, `7,565` operational records, `636` clean benchmark discharge cycles across `B0005`, `B0006`, `B0007`, and `B0018`).

## Project Structure

```text
EVIntelligence/
├── data/
│   ├── raw/                        # Preserved raw NASA .zip and extracted .mat files
│   └── processed/                  # Cleaned operational logs, benchmark cycles, modeling CSV
├── notebooks/
│   └── EV_Battery_Health_Prediction.ipynb   # Single consolidated executed ML notebook
├── models/                         # Saved .pkl models & preprocessors trained in notebook
├── results/
│   ├── graphs/                     # 11 consolidated notebook figures (fig01..fig11)
│   ├── tables/                     # EDA, comparison, feature importance & error tables
│   └── metrics/                    # notebook_summary_metrics.json
├── screenshots/                    # 7 live Streamlit application screenshots
├── reports/
│   └── EV_Battery_Health_Prediction_Final_Report.pdf   # Consolidated 12-chapter PDF report
├── src/                            # Modular data cleaning, ML & PDF generation helpers
├── app.py                          # EV Battery Health Monitor (7-page Streamlit app)
├── requirements.txt
└── README.md
```

## Reproducibility & Execution Instructions

```powershell
# 1. Install dependencies (Python 3.10+)
pip install -r requirements.txt

# 2. (Optional) Re-run notebook from scratch
python -m src.build_main_notebook

# 3. Launch EV Battery Health Monitor Streamlit Application
streamlit run app.py

# 4. (Optional) Capture live dashboard screenshots & regenerate consolidated PDF report
python -m src.capture_screenshots
python -m src.build_consolidated_pdf
```

## Repository & Colab Links

- **GitHub Repository:** https://github.com/guptaansh97100/EV-Battery-Health-Prediction
- **Google Colab Notebook:** https://colab.research.google.com/github/guptaansh97100/EV-Battery-Health-Prediction/blob/main/notebooks/EV_Battery_Health_Prediction.ipynb
- **Official NASA Dataset:** https://phm-datasets.s3.amazonaws.com/NASA/5.+Battery+Data+Set.zip
- **Kaggle Mirror:** https://www.kaggle.com/datasets/patrickfleith/nasa-battery-dataset
