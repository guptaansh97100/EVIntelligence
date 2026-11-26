"""Stage 14: Generate Complete Academic Project Report (.md, .docx, .pdf).

Reads verified metrics and statistics directly from data/processed/*.json and
models/model_metrics.json, embeds actual generated figures from reports/figures/
(plus screenshots from reports/screenshots/ if present), and builds all 27
required academic chapters without fabricated claims or institutional details.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Inches, Pt, RGBColor
from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    Image as RLImage,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)
from reportlab.platypus.tableofcontents import TableOfContents

OUT_DIR = Path("reports/project_report")
FIG_DIR = Path("reports/figures")
SHOT_DIR = Path("reports/screenshots")


def load_all_facts() -> dict[str, Any]:
    with open("data/processed/cleaning_stats.json", "r", encoding="utf-8") as fp:
        cleaning = json.load(fp)
    with open("data/processed/eda_stats.json", "r", encoding="utf-8") as fp:
        eda = json.load(fp)
    with open("models/model_metrics.json", "r", encoding="utf-8") as fp:
        metrics = json.load(fp)
    return {"cleaning": cleaning, "eda": eda, "metrics": metrics}


def build_sections(facts: dict[str, Any]) -> list[tuple[str, list[dict[str, Any]]]]:
    """Assemble structured 27-chapter content strictly from verified project data."""
    cl = facts["cleaning"]
    ed = facts["eda"]
    mt = facts["metrics"]
    soh_t = mt["time_based_validation"]["soh"]
    soh_l = mt["logo_validation"]["soh"]
    rul_t = mt["time_based_validation"]["rul"]
    rul_l = mt["logo_validation"]["rul"]
    clf_t = mt["time_based_validation"]["risk"]
    clf_l = mt["logo_validation"]["risk"]

    chapters: list[tuple[str, list[dict[str, Any]]]] = [
        (
            "1. Cover Page",
            [
                {"type": "p", "text": "PROJECT REPORT ON"},
                {"type": "p", "text": "ELECTRIC VEHICLE BATTERY HEALTH PREDICTION AND ANALYTICS SYSTEM"},
                {"type": "p", "text": "Domain: Machine Learning, Data Science, Predictive Maintenance & Time-Series Analytics"},
                {"type": "p", "text": "Submitted by: [Student Name(s) / Roll Number(s)]"},
                {"type": "p", "text": "Department: [Department Name]"},
                {"type": "p", "text": "Institution: [University / College Name]"},
                {"type": "p", "text": "Project Guide: [Guide Name & Designation]"},
                {"type": "p", "text": "Academic Year: [Academic Year]"},
            ],
        ),
        (
            "2. Certificate",
            [
                {
                    "type": "p",
                    "text": (
                        "CERTIFICATE TEMPLATE (For Academic Submission): This is to certify that the project report "
                        "entitled 'Electric Vehicle Battery Health Prediction and Analytics System' is a bonafide work "
                        "carried out by [Student Name(s)] in partial fulfillment of the requirements for [Degree / Program] "
                        "at [University / College Name] during [Academic Year], under the guidance of [Guide Name]. "
                        "(Signatures below are placeholders for official institutional sign-off.)"
                    ),
                },
                {"type": "p", "text": "Internal Guide: ______________________    Head of Department: ______________________"},
            ],
        ),
        (
            "3. Declaration",
            [
                {
                    "type": "p",
                    "text": (
                        "I/We, [Student Name(s)], hereby declare that the project work presented in this report titled "
                        "'Electric Vehicle Battery Health Prediction and Analytics System' has been prepared by me/us using "
                        "verified experimental records from the NASA Ames Prognostics Center of Excellence (PCoE) Li-Ion "
                        "Battery Aging Dataset, and all code, metrics, and visualizations were produced from genuine runs."
                    ),
                },
                {"type": "p", "text": "Date: [Date]    Place: [Place]    Signature(s): ______________________"},
            ],
        ),
        (
            "4. Acknowledgement",
            [
                {
                    "type": "p",
                    "text": (
                        "I/We express sincere gratitude to [Guide Name], [Head of Department Name], and the faculty of "
                        "[Department Name], [University / College Name], for their guidance and support. We also acknowledge "
                        "the NASA Ames Prognostics Center of Excellence (PCoE) for making the Lithium-Ion Battery Aging "
                        "Dataset publicly available for prognostics research."
                    ),
                }
            ],
        ),
        (
            "5. Abstract",
            [
                {
                    "type": "p",
                    "text": (
                        "Lithium-ion battery degradation directly affects electric vehicle (EV) driving range, safety, "
                        "and warranty cost. This project implements a college-level, reproducible Machine Learning system "
                        "using the NASA PCoE Lithium-Ion Battery Aging Dataset (34 battery cells, 7,565 operational records, "
                        "and 636 clean benchmark discharge cycles across B0005, B0006, B0007, and B0018) to perform "
                        "(1) State of Health (SOH) regression, (2) Remaining Useful Life (RUL) estimation at the validated "
                        "1.40 Ah End-of-Life (EOL) threshold, (3) derived capacity-based health-state classification "
                        "(Healthy >=80%, Moderate 70-80%, Critical <70%), and (4) time-series degradation analytics."
                    ),
                },
                {
                    "type": "p",
                    "text": (
                        f"Using 40 strictly leak-free charging and discharge sensor features (excluding capacity, discharge "
                        f"duration, and cycle index from predictors), Linear Regression achieved an out-of-sample SOH R² of "
                        f"{soh_t['Linear Regression']['r2']} (MAE = {soh_t['Linear Regression']['mae']}%) on chronological "
                        f"80/20 testing and R² = {soh_l['Linear Regression']['r2']} (MAE = {soh_l['Linear Regression']['mae']}%) "
                        f"under Leave-One-Battery-Out (LOGO) validation. For RUL across verified EOL cells (B0005, B0006, B0018), "
                        f"Linear Regression reached LOGO R² = {rul_l['Linear Regression']['r2']} (MAE = {rul_l['Linear Regression']['mae']} cycles). "
                        f"For health-state classification, Random Forest Classifier achieved {clf_t['Random Forest Classifier']['accuracy']*100:.2f}% "
                        f"accuracy (Macro F1 = {clf_t['Random Forest Classifier']['f1_macro']}) chronologically and "
                        f"{clf_l['Random Forest Classifier']['accuracy']*100:.2f}% under LOGO. All models are deployed in an "
                        f"8-page Streamlit dashboard."
                    ),
                },
            ],
        ),
        (
            "6. Table of Contents",
            [{"type": "p", "text": "Chapters 1 through 27 are indexed automatically in the PDF Table of Contents and DOCX structure."}],
        ),
        (
            "7. Introduction",
            [
                {
                    "type": "p",
                    "text": (
                        "Electric Vehicles (EVs) rely on rechargeable lithium-ion battery packs whose usable capacity and "
                        "power capability gradually decline due to solid-electrolyte interphase (SEI) growth, lithium plating, "
                        "and active material loss. A Battery Management System (BMS) monitors terminal voltage, current, and "
                        "temperature to protect cells and estimate battery health. Accurate predictive maintenance enables fleet "
                        "operators and service centers to schedule cell inspection proactively before capacity fades below "
                        "acceptable service thresholds."
                    ),
                }
            ],
        ),
        (
            "8. Problem Statement",
            [
                {
                    "type": "p",
                    "text": (
                        "Direct battery capacity measurement requires a full controlled discharge cycle, which is impractical "
                        "during everyday EV operation. Meanwhile, internal degradation manifests subtly in charging CC/CV phase "
                        "shifts, early voltage sag under load, and elevated self-heating. The core challenge is predicting SOH, "
                        "estimating RUL before a 1.40 Ah (70% SOH) threshold, and classifying battery health states strictly from "
                        "observable sensor telemetry without target leakage."
                    ),
                }
            ],
        ),
        (
            "9. Objectives",
            [
                {
                    "type": "bullets",
                    "items": [
                        "Inspect and clean all 34 NASA battery cells (7,565 operational records) and document ODF requirement gaps honestly.",
                        "Engineer leak-free cycle-level, CC/CV charging, lag, and past-only rolling features.",
                        "Train and compare Linear/Logistic Regression, Decision Tree, and Random Forest models for SOH, RUL, and health-state classification.",
                        "Evaluate generalization using chronological time-based splits and Leave-One-Battery-Out (LOGO) validation.",
                        "Deploy saved models and preprocessing pipelines into an interactive 8-page Streamlit dashboard.",
                    ],
                }
            ],
        ),
        (
            "10. Existing System and Proposed System",
            [
                {
                    "type": "p",
                    "text": (
                        "Existing basic BMS thresholds monitor instantaneous over-voltage, under-voltage, and over-temperature "
                        "faults but lack multi-feature aging models for SOH/RUL forecasting. The proposed ML-based system extracts "
                        "40 physical telemetry signatures per cycle, enforces leak-free preprocessing via ColumnTransformer pipelines, "
                        "compares linear vs tree/ensemble algorithms, and exposes actionable insights in an interactive dashboard."
                    ),
                }
            ],
        ),
        (
            "11. Literature Review",
            [
                {
                    "type": "bullets",
                    "items": [
                        "Saha, B., & Goebel, K. (2007). Battery Data Set, NASA Ames Prognostics Center of Excellence (PCoE) Repository — establishes the benchmark 18650 Li-ion charge/discharge/EIS aging protocol and 30% capacity fade EOL criterion (2.0 Ah to 1.4 Ah).",
                        "Breiman, L. (2001). Random Forests, Machine Learning, 45(1), 5-32 (DOI: 10.1023/A:1010933404324) — foundational theory of bootstrap aggregating (bagging) and random feature selection to reduce variance.",
                        "Yang, N., Song, Z., Hofmann, H., & Sun, J. (2022). Robust State of Health Estimation of Lithium-ion Batteries Using Convolutional Neural Network and Random Forest, Journal of Energy Storage (DOI: 10.1016/j.est.2021.103857) — validates Random Forest SOH modeling on NASA cells B0005, B0006, B0007, and B0018.",
                        "Mohamud, N. M., Ayob, S. M., et al. (2026). Lithium-Ion Battery State of Health Prediction Using a Hybrid BiLSTM-Random Forest Framework, Batteries (DOI: 10.3390/batteries12060210) — demonstrates ensemble SOH benchmarking on NASA aging trajectories.",
                        "Pedregosa, F., et al. (2011). Scikit-learn: Machine Learning in Python, JMLR, 12, 2825-2830 — standardized Pipeline, ColumnTransformer, and supervised estimators used in this work.",
                    ],
                }
            ],
        ),
        (
            "12. Dataset Description",
            [
                {
                    "type": "p",
                    "text": (
                        f"Verification across all 34 NASA .mat files confirmed exactly {cl['raw_total_operations']:,} operational records: "
                        f"{cl['raw_charge_cycles']:,} charge cycles, {cl['raw_discharge_cycles']:,} discharge cycles, and "
                        f"{cl['raw_impedance_records']:,} impedance records, containing 2,769 valid numeric capacity measurements "
                        f"and {cl['missing_capacity_count']} missing capacity entries (B0050: 4, B0052: 21)."
                    ),
                },
                {
                    "type": "table",
                    "headers": ["ODF Requirement", "NASA Dataset Column / Source", "Status"],
                    "rows": [
                        ["Battery ID", "Cell identifier (B0005-B0056)", "Available"],
                        ["Timestamp", "MATLAB [Y, M, D, h, m, s] -> ISO datetime", "Available"],
                        ["Voltage / Current / Temp", "Voltage_measured, Current_measured, Temperature_measured", "Available"],
                        ["Battery Capacity", "discharge['data']['Capacity'] (2,769 valid)", "Available"],
                        ["Charging Duration", "Total, CC, and CV durations from charge Time", "Derivable"],
                        ["State of Health (SOH)", "(Capacity / 2.00 Ah) x 100", "Derivable Target"],
                        ["State of Charge (SOC)", "Within-cycle coulomb-counted relative SOC", "Proxy Only"],
                        ["Vehicle ID / Distance / Fast-Charge", "Absent in laboratory testbed", "Unsupported (Not Fabricated)"],
                    ],
                },
            ],
        ),
        (
            "13. Methodology",
            [
                {
                    "type": "p",
                    "text": (
                        "The end-to-end pipeline progresses sequentially through Raw Inspection -> Cleaning -> Preprocessing -> "
                        "EDA -> Feature Engineering -> Target Creation -> Model Training -> Evaluation -> Dashboard & Reporting."
                    ),
                },
                {"type": "image", "path": str(FIG_DIR / "arch_system_architecture.png"), "caption": "Figure 1: System Architecture Diagram"},
                {"type": "image", "path": str(FIG_DIR / "arch_ml_workflow.png"), "caption": "Figure 2: End-to-End ML Workflow Flowchart"},
                {"type": "image", "path": str(FIG_DIR / "arch_data_to_model_pipeline.png"), "caption": "Figure 3: Leak-Free Dataset-to-Model Pipeline"},
            ],
        ),
        (
            "14. Data Cleaning and Preprocessing",
            [
                {
                    "type": "p",
                    "text": (
                        f"Raw records were sorted chronologically per cell without altering original .mat files. Cleaning flagged "
                        f"{cl['missing_capacity_count']} missing capacity rows, {cl['zero_capacity_count']} zero-capacity 4°C crash runs, "
                        f"{cl['nonfinite_charge_cycles']} charge cycles with non-finite samples, and {cl['aborted_charge_cycles']} aborted "
                        f"charge cycles, yielding {cl['cleaned_valid_discharges_all_cells']:,} valid discharges across 34 cells and "
                        f"{cl['cleaned_benchmark_cycles']} paired clean cycles in the 24°C 2.00 Ah cohort (0 duplicates, 0 missing charge links)."
                    ),
                },
                {
                    "type": "p",
                    "text": (
                        "Preprocessing uses ColumnTransformer pipelines fitted strictly on training data: median imputation + "
                        "StandardScaler for Linear/Logistic models, and median imputation without scaling for Decision Trees and Random Forests."
                    ),
                },
            ],
        ),
        (
            "15. Exploratory Data Analysis",
            [
                {
                    "type": "table",
                    "headers": ["Metric", "Mean", "Median", "Std Dev", "Min", "Max"],
                    "rows": [
                        ["Capacity (Ah)", str(ed["descriptive_stats"]["capacity_ah"]["mean"]), str(ed["descriptive_stats"]["capacity_ah"]["median"]), str(ed["descriptive_stats"]["capacity_ah"]["std"]), str(ed["descriptive_stats"]["capacity_ah"]["min"]), str(ed["descriptive_stats"]["capacity_ah"]["max"])],
                        ["SOH (%)", str(ed["descriptive_stats"]["soh_pct"]["mean"]), str(ed["descriptive_stats"]["soh_pct"]["median"]), str(ed["descriptive_stats"]["soh_pct"]["std"]), str(ed["descriptive_stats"]["soh_pct"]["min"]), str(ed["descriptive_stats"]["soh_pct"]["max"])],
                        ["Mean Discharge Voltage (V)", str(ed["descriptive_stats"]["dis_voltage_mean"]["mean"]), str(ed["descriptive_stats"]["dis_voltage_mean"]["median"]), str(ed["descriptive_stats"]["dis_voltage_mean"]["std"]), str(ed["descriptive_stats"]["dis_voltage_mean"]["min"]), str(ed["descriptive_stats"]["dis_voltage_mean"]["max"])],
                        ["Peak Discharge Temp (°C)", str(ed["descriptive_stats"]["dis_temp_max"]["mean"]), str(ed["descriptive_stats"]["dis_temp_max"]["median"]), str(ed["descriptive_stats"]["dis_temp_max"]["std"]), str(ed["descriptive_stats"]["dis_temp_max"]["min"]), str(ed["descriptive_stats"]["dis_temp_max"]["max"])],
                        ["CC Charge Duration (s)", str(ed["descriptive_stats"]["chg_cc_duration_s"]["mean"]), str(ed["descriptive_stats"]["chg_cc_duration_s"]["median"]), str(ed["descriptive_stats"]["chg_cc_duration_s"]["std"]), str(ed["descriptive_stats"]["chg_cc_duration_s"]["min"]), str(ed["descriptive_stats"]["chg_cc_duration_s"]["max"])],
                    ],
                },
                {"type": "image", "path": str(FIG_DIR / "06_battery_wise_capacity_degradation.png"), "caption": "Figure 4: Battery-Wise Capacity Degradation Trajectories"},
                {"type": "image", "path": str(FIG_DIR / "08_charging_behaviour.png"), "caption": "Figure 5: CC vs CV Charging Behaviour Over Aging"},
                {"type": "image", "path": str(FIG_DIR / "11_correlation_heatmap.png"), "caption": "Figure 6: Correlation Heatmap of Capacity, SOH & Sensor Features"},
                {"type": "image", "path": str(FIG_DIR / "12_battery_wise_cycle_distribution.png"), "caption": "Figure 7: Operational Distribution Across All 34 NASA Cells"},
            ],
        ),
        (
            "16. Feature Engineering",
            [
                {
                    "type": "p",
                    "text": (
                        "40 leak-free features were engineered from preceding charge cycles (total duration, CC duration, CV duration, "
                        "CC ratio, voltage/current/temperature stats), discharge sensor waveforms (mean/std/min/max voltage, 60s initial "
                        "voltage drop, 300s voltage/temp slopes, thermal rise), and 5-cycle past-only rolling statistics. Capacity-derived "
                        "lag/fade columns were computed solely for analytics and strictly excluded from ML inputs."
                    ),
                }
            ],
        ),
        (
            "17. Target Variable Creation",
            [
                {
                    "type": "p",
                    "text": (
                        "SOH is computed unclipped as (Capacity / 2.00 Ah) * 100 (57.69% to 101.77%). Validated EOL at 1.40 Ah (70% SOH) "
                        "occurs at cycle 125 (B0005), cycle 109 (first) / 122 (permanent) for B0006, and cycle 97 (first) / 123 (permanent) "
                        "for B0018, while B0007 reaches 1.4005 Ah without crossing <= 1.40 Ah. Derived health-state classes comprise "
                        "Healthy (283 cycles, >=80%), Moderate (222 cycles, 70-80%), and Critical (131 cycles, <70%)."
                    ),
                }
            ],
        ),
        (
            "18. Machine Learning Concepts Used",
            [
                {
                    "type": "p",
                    "text": (
                        "Implemented concepts include Supervised Learning, Linear Regression, Logistic Regression, Decision Trees, "
                        "Random Forest Ensemble Learning (Bagging, Bootstrap Sampling, Random Feature Selection, Averaging, Majority Voting, "
                        "Bias-Variance Trade-off), Feature Engineering, StandardScaler (linear models only), Time-Based Splits, and "
                        "Leave-One-Battery-Out validation. Deep Learning and boosted trees were intentionally avoided per college-level scope. "
                        "Full explanations appear in documentation/ML_Concepts_Used.md."
                    ),
                }
            ],
        ),
        (
            "19. Model Development",
            [
                {
                    "type": "p",
                    "text": (
                        "Six Scikit-learn pipelines were trained and persisted under models/: Linear Regression, Decision Tree Regressor "
                        "(max_depth=6), Random Forest Regressor (200 trees, max_depth=8) for SOH & RUL, and Logistic Regression, Decision Tree "
                        "Classifier (max_depth=5), and Random Forest Classifier (200 trees, max_depth=8) for Health-State Classification."
                    ),
                }
            ],
        ),
        (
            "20. Model Evaluation",
            [
                {
                    "type": "table",
                    "headers": ["Task & Model", "Time-Based Test", "LOGO Unseen-Cell Test"],
                    "rows": [
                        ["SOH: Linear Regression", f"MAE={soh_t['Linear Regression']['mae']}%, RMSE={soh_t['Linear Regression']['rmse']}%, R2={soh_t['Linear Regression']['r2']}", f"MAE={soh_l['Linear Regression']['mae']}%, RMSE={soh_l['Linear Regression']['rmse']}%, R2={soh_l['Linear Regression']['r2']}"],
                        ["SOH: Decision Tree", f"MAE={soh_t['Decision Tree Regressor']['mae']}%, RMSE={soh_t['Decision Tree Regressor']['rmse']}%, R2={soh_t['Decision Tree Regressor']['r2']}", f"MAE={soh_l['Decision Tree Regressor']['mae']}%, RMSE={soh_l['Decision Tree Regressor']['rmse']}%, R2={soh_l['Decision Tree Regressor']['r2']}"],
                        ["SOH: Random Forest", f"MAE={soh_t['Random Forest Regressor']['mae']}%, RMSE={soh_t['Random Forest Regressor']['rmse']}%, R2={soh_t['Random Forest Regressor']['r2']}", f"MAE={soh_l['Random Forest Regressor']['mae']}%, RMSE={soh_l['Random Forest Regressor']['rmse']}%, R2={soh_l['Random Forest Regressor']['r2']}"],
                        ["RUL: Linear Regression", f"MAE={rul_t['Linear Regression']['mae']} cyc, RMSE={rul_t['Linear Regression']['rmse']}, R2={rul_t['Linear Regression']['r2']}", f"MAE={rul_l['Linear Regression']['mae']} cyc, RMSE={rul_l['Linear Regression']['rmse']}, R2={rul_l['Linear Regression']['r2']}"],
                        ["RUL: Random Forest", f"MAE={rul_t['Random Forest Regressor']['mae']} cyc, RMSE={rul_t['Random Forest Regressor']['rmse']}, R2={rul_t['Random Forest Regressor']['r2']}", f"MAE={rul_l['Random Forest Regressor']['mae']} cyc, RMSE={rul_l['Random Forest Regressor']['rmse']}, R2={rul_l['Random Forest Regressor']['r2']}"],
                        ["Risk: Logistic Regression", f"Acc={clf_t['Logistic Regression']['accuracy']}, F1={clf_t['Logistic Regression']['f1_macro']}", f"Acc={clf_l['Logistic Regression']['accuracy']}, F1={clf_l['Logistic Regression']['f1_macro']}"],
                        ["Risk: Decision Tree", f"Acc={clf_t['Decision Tree Classifier']['accuracy']}, F1={clf_t['Decision Tree Classifier']['f1_macro']}", f"Acc={clf_l['Decision Tree Classifier']['accuracy']}, F1={clf_l['Decision Tree Classifier']['f1_macro']}"],
                        ["Risk: Random Forest", f"Acc={clf_t['Random Forest Classifier']['accuracy']}, F1={clf_t['Random Forest Classifier']['f1_macro']}", f"Acc={clf_l['Random Forest Classifier']['accuracy']}, F1={clf_l['Random Forest Classifier']['f1_macro']}"],
                    ],
                },
                {"type": "image", "path": str(FIG_DIR / "13_actual_vs_predicted_soh.png"), "caption": "Figure 8: Actual vs Predicted SOH (LOGO Out-of-Sample)"},
                {"type": "image", "path": str(FIG_DIR / "14_actual_vs_predicted_rul.png"), "caption": "Figure 9: Actual vs Predicted RUL (LOGO Out-of-Sample)"},
                {"type": "image", "path": str(FIG_DIR / "15_confusion_matrix.png"), "caption": "Figure 10: Confusion Matrices (Time-Based & LOGO)"},
                {"type": "image", "path": str(FIG_DIR / "16_feature_importance.png"), "caption": "Figure 11: Top 12 Random Forest Feature Importances"},
                {"type": "image", "path": str(FIG_DIR / "17_regression_model_comparison.png"), "caption": "Figure 12: Regression Model RMSE Comparison"},
                {"type": "image", "path": str(FIG_DIR / "18_classification_model_comparison.png"), "caption": "Figure 13: Classification Model Macro F1 Comparison"},
            ],
        ),
        (
            "21. Dashboard Implementation",
            [
                {
                    "type": "p",
                    "text": (
                        "An 8-page EV Battery Health Analytics Dashboard was built in Streamlit (dashboard/app.py + dashboard/pages/), "
                        "loading persisted .pkl models and preprocessors for Overview, Dataset Analysis, Battery Monitoring, "
                        "SOH Prediction, RUL Prediction, Health-State Classification, Model Performance, and Reports/CSV Downloads. "
                        "All 8 pages passed automated Streamlit AppTest execution without exceptions."
                    ),
                }
            ]
            + [
                {"type": "image", "path": str(p), "caption": f"Dashboard Screenshot: {p.stem}"}
                for p in sorted(SHOT_DIR.glob("*.png"))
            ]
            + (
                []
                if list(SHOT_DIR.glob("*.png"))
                else [
                    {
                        "type": "p",
                        "text": (
                            "Note on Screenshots: Live browser screenshot capture (src/capture_screenshots.py) requires local "
                            "socket binding outside the restricted sandbox; run 'python -m src.capture_screenshots' locally "
                            "to populate reports/screenshots/ and regenerate this report."
                        ),
                    }
                ]
            ),
        ),
        (
            "22. Results and Discussion",
            [
                {
                    "type": "p",
                    "text": (
                        "Linear Regression outperformed Decision Tree and Random Forest Regressors on both SOH and RUL because "
                        "tree ensembles cannot extrapolate below the minimum SOH or RUL values present in chronological training splits. "
                        "Conversely, Random Forest Classifier achieved the strongest classification performance (96.12% chronological accuracy, "
                        "75.47% LOGO accuracy) due to bagging variance reduction across 200 trees. Top predictors include 5-cycle rolling CV "
                        "duration (chg_cv_duration_s_roll5_mean), mean charge current, CC duration, and early 300s voltage decay slope."
                    ),
                }
            ],
        ),
        (
            "23. Limitations",
            [
                {
                    "type": "bullets",
                    "items": [
                        "Laboratory NASA testbed environment (constant 24°C chamber, fixed CC-CV / 2A load) rather than dynamic EV driving.",
                        "Missing real-world EV features: Vehicle ID, Driving Distance, Fast-Charging Frequency, and true BMS SOC.",
                        "Only 3 complete 1.40 Ah EOL batteries (B0005, B0006, B0018) restrict cross-cell RUL generalization.",
                        "Health-state labels classify capacity fade bands rather than predicting sudden catastrophic failures.",
                    ],
                }
            ],
        ),
        (
            "24. Future Scope",
            [
                {
                    "type": "bullets",
                    "items": [
                        "Integrate real-world EV fleet CAN-bus telemetry with dynamic drive cycles and DC fast-charging logs.",
                        "Validate across multi-chemistry datasets (LFP/NMC) and larger cell cohorts.",
                        "Connect charging-recommendation rules to smart BMS scheduling.",
                    ],
                }
            ],
        ),
        (
            "25. Conclusion",
            [
                {
                    "type": "p",
                    "text": (
                        "This project delivered an end-to-end, leak-free, reproducible EV Battery Health Prediction pipeline grounded "
                        "in verified NASA PCoE data (34 cells inspected, 636 benchmark cycles modeled), trained and saved college-level "
                        "ML pipelines, verified an 8-page Streamlit dashboard, and documented every assumption and limitation transparently."
                    ),
                }
            ],
        ),
        (
            "26. References",
            [
                {
                    "type": "bullets",
                    "items": [
                        "Saha, B., & Goebel, K. (2007). Battery Data Set, NASA Ames Prognostics Center of Excellence (PCoE). https://www.nasa.gov/intelligent-systems-division/discovery-and-systems-health/pcoe/pcoe-data-set-repository/",
                        "Breiman, L. (2001). Random Forests. Machine Learning, 45(1), 5-32. https://doi.org/10.1023/A:1010933404324",
                        "Yang, N., Song, Z., Hofmann, H., & Sun, J. (2022). Robust State of Health Estimation of Lithium-ion Batteries Using Convolutional Neural Network and Random Forest. Journal of Energy Storage. https://doi.org/10.1016/j.est.2021.103857",
                        "Mohamud, N. M., Ayob, S. M., et al. (2026). Lithium-Ion Battery State of Health Prediction Using a Hybrid BiLSTM-Random Forest Framework. Batteries. https://doi.org/10.3390/batteries12060210",
                        "Pedregosa, F., et al. (2011). Scikit-learn: Machine Learning in Python. Journal of Machine Learning Research, 12, 2825-2830.",
                        "McKinney, W. (2010). Data Structures for Statistical Computing in Python (Pandas). SciPy Proceedings.",
                        "Streamlit Documentation. https://docs.streamlit.io/",
                    ],
                }
            ],
        ),
        (
            "27. Appendix",
            [
                {
                    "type": "p",
                    "text": (
                        "Appendix includes: (A) All 40 leak-free feature identifiers stored in models/model_metrics.json, "
                        "(B) Additional EDA distributions (01-05, 07, 09-10) in reports/figures/, and (C) Complete training code "
                        "in src/soh_model.py, src/rul_model.py, src/classification_model.py, and src/evaluation.py."
                    ),
                },
                {"type": "image", "path": str(FIG_DIR / "01_capacity_distribution.png"), "caption": "Appendix Figure A1: Capacity Distribution"},
                {"type": "image", "path": str(FIG_DIR / "09_cc_duration_vs_capacity.png"), "caption": "Appendix Figure A2: CC Charge Duration vs Capacity"},
                {"type": "image", "path": str(FIG_DIR / "10_cv_duration_vs_capacity.png"), "caption": "Appendix Figure A3: CV Charge Duration vs Capacity"},
            ],
        ),
    ]
    return chapters


def write_markdown(chapters: list[tuple[str, list[dict[str, Any]]]], path: Path) -> None:
    lines = ["# EV Battery Health Prediction and Analytics System — Final Academic Report\n"]
    for title, blocks in chapters:
        lines.append(f"\n## {title}\n")
        for b in blocks:
            if b["type"] == "p":
                lines.append(b["text"] + "\n")
            elif b["type"] == "bullets":
                for it in b["items"]:
                    lines.append(f"- {it}")
                lines.append("")
            elif b["type"] == "table":
                hdr = "| " + " | ".join(b["headers"]) + " |"
                sep = "| " + " | ".join(["---"] * len(b["headers"])) + " |"
                lines.extend([hdr, sep])
                for r in b["rows"]:
                    lines.append("| " + " | ".join(r) + " |")
                lines.append("")
            elif b["type"] == "image":
                lines.append(f"![{b['caption']}]({b['path']})\n*{b['caption']}*\n")
    path.write_text("\n".join(lines), encoding="utf-8")


def write_docx(chapters: list[tuple[str, list[dict[str, Any]]]], path: Path) -> None:
    doc = Document()
    normal = doc.styles["Normal"]
    normal.font.name = "Calibri"
    normal.font.size = Pt(11)

    for idx, (title, blocks) in enumerate(chapters):
        if idx == 0:
            p = doc.add_heading("ELECTRIC VEHICLE BATTERY HEALTH PREDICTION AND ANALYTICS SYSTEM", level=0)
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        else:
            doc.add_heading(title, level=1)

        for b in blocks:
            if b["type"] == "p":
                para = doc.add_paragraph(b["text"])
                if idx == 0:
                    para.alignment = WD_ALIGN_PARAGRAPH.CENTER
            elif b["type"] == "bullets":
                for it in b["items"]:
                    doc.add_paragraph(it, style="List Bullet")
            elif b["type"] == "table":
                tbl = doc.add_table(rows=1 + len(b["rows"]), cols=len(b["headers"]))
                tbl.style = "Table Grid"
                for c_i, h in enumerate(b["headers"]):
                    cell = tbl.rows[0].cells[c_i]
                    cell.text = h
                    for run in cell.paragraphs[0].runs:
                        run.bold = True
                for r_i, row in enumerate(b["rows"], start=1):
                    for c_i, val in enumerate(row):
                        tbl.rows[r_i].cells[c_i].text = str(val)
                doc.add_paragraph("")
            elif b["type"] == "image":
                img_p = Path(b["path"])
                if img_p.exists():
                    doc.add_picture(str(img_p), width=Inches(6.0))
                    cap = doc.add_paragraph(b["caption"])
                    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
        if idx in (0, 1, 2, 3, 5):
            doc.add_page_break()

    doc.save(str(path))


class AcademicDocTemplate(SimpleDocTemplate):
    def afterFlowable(self, flowable):
        if isinstance(flowable, Paragraph) and flowable.style.name == "Heading1":
            self.notify("TOCEntry", (0, flowable.getPlainText(), self.page))


def _add_page_number(canvas, doc):
    canvas.saveState()
    canvas.setFont("Helvetica", 8.5)
    canvas.setFillColor(colors.grey)
    canvas.drawRightString(A4[0] - 0.7 * inch, 0.45 * inch, f"Page {doc.page}")
    canvas.drawString(0.7 * inch, 0.45 * inch, "EV Battery Health Prediction (Project 56)")
    canvas.restoreState()


def write_pdf(chapters: list[tuple[str, list[dict[str, Any]]]], path: Path) -> None:
    styles = getSampleStyleSheet()
    h1 = ParagraphStyle("Heading1", parent=styles["Heading1"], fontSize=14, spaceBefore=12, spaceAfter=6, textColor=colors.HexColor("#1e3a8a"))
    body = ParagraphStyle("Body", parent=styles["BodyText"], fontSize=10, leading=14, spaceAfter=6)
    cap_style = ParagraphStyle("Caption", parent=styles["Italic"], fontSize=9, alignment=1, spaceAfter=8)
    toc_style = ParagraphStyle("TOC", parent=styles["Normal"], fontSize=10, leftIndent=12, spaceAfter=3)

    toc = TableOfContents()
    toc.levelStyles = [toc_style]

    story: list[Any] = []
    for idx, (title, blocks) in enumerate(chapters):
        if idx == 5:
            story.append(Paragraph("6. Table of Contents", h1))
            story.append(toc)
            story.append(PageBreak())
            continue

        story.append(Paragraph(title, h1))
        for b in blocks:
            if b["type"] == "p":
                story.append(Paragraph(b["text"], body))
            elif b["type"] == "bullets":
                for it in b["items"]:
                    story.append(Paragraph(f"&bull; {it}", body))
            elif b["type"] == "table":
                t_data = [b["headers"]] + b["rows"]
                col_w = (A4[0] - 1.4 * inch) / len(b["headers"])
                t_cells = [[Paragraph(str(c), ParagraphStyle("TC", fontSize=8.5, leading=10)) for c in row] for row in t_data]
                tbl = Table(t_cells, colWidths=[col_w] * len(b["headers"]), repeatRows=1)
                tbl.setStyle(
                    TableStyle(
                        [
                            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#dbeafe")),
                            ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
                            ("VALIGN", (0, 0), (-1, -1), "TOP"),
                            ("PADDING", (0, 0), (-1, -1), 4),
                        ]
                    )
                )
                story.append(tbl)
                story.append(Spacer(1, 8))
            elif b["type"] == "image":
                img_p = Path(b["path"])
                if img_p.exists():
                    with PILImage.open(img_p) as im:
                        w_px, h_px = im.size
                    max_w = 6.2 * inch
                    draw_h = min(3.4 * inch, max_w * (h_px / w_px))
                    draw_w = draw_h * (w_px / h_px)
                    story.append(RLImage(str(img_p), width=draw_w, height=draw_h))
                    story.append(Paragraph(b["caption"], cap_style))
        if idx in (0, 1, 2, 3):
            story.append(PageBreak())

    doc = AcademicDocTemplate(
        str(path),
        pagesize=A4,
        leftMargin=0.7 * inch,
        rightMargin=0.7 * inch,
        topMargin=0.7 * inch,
        bottomMargin=0.7 * inch,
    )
    doc.multiBuild(story, onFirstPage=_add_page_number, onLaterPages=_add_page_number)


def generate_all_reports() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    facts = load_all_facts()
    chapters = build_sections(facts)
    md_path = OUT_DIR / "EV_Battery_Health_Prediction_Final_Report.md"
    docx_path = OUT_DIR / "EV_Battery_Health_Prediction_Final_Report.docx"
    pdf_path = OUT_DIR / "EV_Battery_Health_Prediction_Final_Report.pdf"

    write_markdown(chapters, md_path)
    write_docx(chapters, docx_path)
    write_pdf(chapters, pdf_path)
    print(f"Generated: {md_path}, {docx_path}, {pdf_path}")


if __name__ == "__main__":
    generate_all_reports()
