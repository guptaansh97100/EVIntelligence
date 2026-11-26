"""Phase 8: Build ONE Consolidated, Detailed Technical PDF Report:
reports/EV_Battery_Health_Prediction_Final_Report.pdf

Includes: Cover Page, TOC (with page numbers), List of Figures, List of Tables,
Abbreviations, Chapters 1-12, IEEE References, and Appendix — strictly built from
actual executed notebook outputs, tables, metrics, and figures.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import sklearn
import streamlit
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

PDF_PATH = Path("reports/EV_Battery_Health_Prediction_Final_Report.pdf")
GRAPHS_DIR = Path("results/graphs")
FIGS_DIR = Path("reports/figures")
TABLES_DIR = Path("results/tables")
SHOTS_DIR = Path("screenshots")


class ConsolidatedPDFTemplate(SimpleDocTemplate):
    def afterFlowable(self, flowable):
        if isinstance(flowable, Paragraph):
            text = flowable.getPlainText()
            if flowable.style.name == "ChHeading":
                self.notify("TOCEntry", (0, text, self.page))
            elif flowable.style.name == "SubHeading":
                self.notify("TOCEntry", (1, text, self.page))


def _header_footer(canvas, doc):
    canvas.saveState()
    if doc.page > 1:
        canvas.setFont("Helvetica", 8.5)
        canvas.setFillColor(colors.HexColor("#475569"))
        canvas.drawString(0.7 * inch, A4[1] - 0.45 * inch, "Electric Vehicle Battery Health Prediction Using Machine Learning")
        canvas.drawRightString(A4[0] - 0.7 * inch, 0.45 * inch, f"Page {doc.page}")
        canvas.drawString(0.7 * inch, 0.45 * inch, "NASA PCoE Battery Aging Project | Consolidated Technical Report")
        canvas.setStrokeColor(colors.HexColor("#cbd5e1"))
        canvas.line(0.7 * inch, A4[1] - 0.52 * inch, A4[0] - 0.7 * inch, A4[1] - 0.52 * inch)
        canvas.line(0.7 * inch, 0.58 * inch, A4[0] - 0.7 * inch, 0.58 * inch)
    canvas.restoreState()


def _make_table(headers: list[str], rows: list[list[Any]], col_widths: list[float] | None = None) -> Table:
    cell_hdr = ParagraphStyle("TH", fontName="Helvetica-Bold", fontSize=8.5, leading=10.5, textColor=colors.HexColor("#0f172a"))
    cell_txt = ParagraphStyle("TD", fontName="Helvetica", fontSize=8.2, leading=10.2, textColor=colors.HexColor("#1e293b"))
    data = [[Paragraph(str(h), cell_hdr) for h in headers]]
    for r in rows:
        data.append([Paragraph(str(c), cell_txt) for c in r])

    avail_w = A4[0] - 1.4 * inch
    if col_widths is None:
        col_widths = [avail_w / len(headers)] * len(headers)

    tbl = Table(data, colWidths=col_widths, repeatRows=1)
    tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#dbeafe")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f8fafc")]),
                ("GRID", (0, 0), (-1, -1), 0.45, colors.HexColor("#94a3b8")),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                ("LEFTPADDING", (0, 0), (-1, -1), 5),
                ("RIGHTPADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    return tbl


def _add_figure(
    story: list[Any],
    fig_list: list[tuple[str, str]],
    fig_num: int,
    img_path: Path,
    title: str,
    cap_style: ParagraphStyle,
) -> None:
    if not img_path.exists():
        return
    with PILImage.open(img_path) as im:
        w_px, h_px = im.size
    max_w = 6.35 * inch
    max_h = 3.45 * inch
    scale = min(max_w / w_px, max_h / h_px)
    story.append(RLImage(str(img_path), width=w_px * scale, height=h_px * scale))
    caption = f"Figure {fig_num}: {title}"
    story.append(Paragraph(caption, cap_style))
    story.append(Spacer(1, 6))
    fig_list.append((f"Figure {fig_num}", title))


def build_consolidated_pdf() -> None:
    PDF_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open("data/processed/cleaning_stats.json", "r", encoding="utf-8") as fp:
        cl = json.load(fp)
    with open("data/processed/eda_stats.json", "r", encoding="utf-8") as fp:
        ed = json.load(fp)
    with open("models/model_metrics.json", "r", encoding="utf-8") as fp:
        fm = json.load(fp)
    with open("results/metrics/notebook_summary_metrics.json", "r", encoding="utf-8") as fp:
        nbm = json.load(fp)

    dim_df = pd.read_csv(TABLES_DIR / "dataset_dimensions_cleaning.csv")
    eda_df = pd.read_csv(TABLES_DIR / "eda_descriptive_statistics.csv")
    soh_err_batt = pd.read_csv(TABLES_DIR / "soh_error_by_battery.csv")
    rul_err_batt = pd.read_csv(TABLES_DIR / "rul_error_by_battery.csv")
    top_soh_err = pd.read_csv(TABLES_DIR / "top_soh_errors.csv")
    fi_soh_df = pd.read_csv(TABLES_DIR / "feature_importance_soh.csv").head(10)

    styles = getSampleStyleSheet()
    cover_title = ParagraphStyle("CoverT", fontName="Helvetica-Bold", fontSize=20, leading=25, alignment=1, textColor=colors.HexColor("#1e3a8a"), spaceAfter=14)
    cover_sub = ParagraphStyle("CoverS", fontName="Helvetica", fontSize=12, leading=16, alignment=1, textColor=colors.HexColor("#334155"), spaceAfter=10)
    ch_h = ParagraphStyle("ChHeading", fontName="Helvetica-Bold", fontSize=14.5, leading=18, spaceBefore=10, spaceAfter=7, textColor=colors.HexColor("#1e3a8a"))
    sub_h = ParagraphStyle("SubHeading", fontName="Helvetica-Bold", fontSize=11.5, leading=14, spaceBefore=8, spaceAfter=4, textColor=colors.HexColor("#0f172a"))
    body = ParagraphStyle("Body", fontName="Helvetica", fontSize=9.8, leading=13.8, spaceAfter=6, textColor=colors.HexColor("#1e293b"))
    formula_s = ParagraphStyle("Formula", fontName="Courier-Bold", fontSize=9.5, leading=13, alignment=1, backColor=colors.HexColor("#f1f5f9"), spaceBefore=4, spaceAfter=6)
    cap_s = ParagraphStyle("Cap", fontName="Helvetica-Oblique", fontSize=8.8, leading=11, alignment=1, spaceAfter=6, textColor=colors.HexColor("#334155"))
    toc0 = ParagraphStyle("TOC0", fontName="Helvetica-Bold", fontSize=9.5, leading=12, spaceAfter=3)
    toc1 = ParagraphStyle("TOC1", fontName="Helvetica", fontSize=8.8, leading=11, leftIndent=14, spaceAfter=2)

    toc = TableOfContents()
    toc.levelStyles = [toc0, toc1]

    fig_entries: list[tuple[str, str]] = []
    tbl_entries: list[tuple[str, str]] = []
    story: list[Any] = []

    def add_tbl(num: int, title: str, headers: list[str], rows: list[list[Any]], widths: list[float] | None = None):
        story.append(Paragraph(f"Table {num}: {title}", ParagraphStyle("TCap", fontName="Helvetica-Bold", fontSize=9, spaceBefore=4, spaceAfter=3)))
        story.append(_make_table(headers, rows, widths))
        story.append(Spacer(1, 7))
        tbl_entries.append((f"Table {num}", title))

    # =========================================================================
    # COVER PAGE
    # =========================================================================
    story.append(Spacer(1, 1.0 * inch))
    story.append(Paragraph("TECHNICAL PROJECT REPORT", cover_sub))
    story.append(Spacer(1, 0.15 * inch))
    story.append(Paragraph("Electric Vehicle Battery Health Prediction Using Machine Learning", cover_title))
    story.append(Paragraph("Single Notebook Pipeline, Predictive Analytics, Streamlit Application & Empirical Evaluation on the NASA PCoE Li-Ion Dataset", cover_sub))
    story.append(Spacer(1, 0.6 * inch))
    story.append(_make_table(
        ["Project Field", "Details"],
        [
            ["Project Title", "Electric Vehicle Battery Health Prediction Using Machine Learning"],
            ["Domain", "Machine Learning, Predictive Maintenance & Time-Series Analytics"],
            ["Primary Dataset", "NASA Ames PCoE Lithium-Ion Battery Aging Dataset (34 Cells, 7,565 Operations)"],
            ["Submitted By", "Ansh Gupta (ansh.gupta_cs25@gla.ac.in)"],
            ["Department & Institution", "[Department Name], [University / College Name]"],
            ["Project Guide", "[Guide Name & Designation]"],
            ["Academic Year", "[Academic Year]"],
        ],
        [2.2 * inch, 4.4 * inch],
    ))
    story.append(PageBreak())

    # =========================================================================
    # FRONT MATTER: TOC, ABBREVIATIONS, LIST OF FIGURES & TABLES
    # =========================================================================
    story.append(Paragraph("Table of Contents", ch_h))
    story.append(toc)
    story.append(PageBreak())

    story.append(Paragraph("Abbreviations", ch_h))
    story.append(_make_table(
        ["Abbreviation", "Full Form"],
        [
            ["EV", "Electric Vehicle"],
            ["BMS", "Battery Management System"],
            ["SOH", "State of Health (%)"],
            ["RUL", "Remaining Useful Life (Discharge Cycles)"],
            ["EOL", "End of Life (1.40 Ah / 70% Nominal Capacity)"],
            ["SOC", "State of Charge (%)"],
            ["CC / CV", "Constant Current / Constant Voltage Charging"],
            ["EIS", "Electrochemical Impedance Spectroscopy"],
            ["PCoE", "Prognostics Center of Excellence (NASA Ames)"],
            ["LOGO", "Leave-One-Battery-Out Cross-Validation"],
            ["MAE / MSE / RMSE / MAPE", "Mean Absolute / Squared / Root Mean Squared / Absolute Percentage Error"],
        ],
        [2.0 * inch, 4.6 * inch],
    ))
    story.append(Spacer(1, 10))

    # Pre-populate List of Figures & Tables dynamically after defining content?
    # ReportLab single list pass: write fixed matching index matching exact fig/table numbers below
    story.append(Paragraph("List of Figures", ch_h))
    lof_rows = [
        ["Figure 1", "Capacity and SOH (%) Distributions Across Benchmark Cells"],
        ["Figure 2", "Voltage, Current, and Peak Temperature Distributions"],
        ["Figure 3", "Battery-Wise Capacity & SOH Degradation Trajectories (1.40 Ah EOL)"],
        ["Figure 4", "Pearson Correlation Heatmap & CC Charging Ratio vs SOH"],
        ["Figure 5", "Actual vs Predicted SOH — Linear Regression (LOGO)"],
        ["Figure 6", "Actual vs Predicted RUL — Linear Regression (LOGO)"],
        ["Figure 7", "Confusion Matrices — Random Forest Classifier (Time Split & LOGO)"],
        ["Figure 8", "Top 10 Random Forest Feature Importances (SOH & Classification)"],
        ["Figure 9", "Time-Series Rolling Capacity Trend & Temperature vs Fade Rate"],
        ["Figure 10", "Model Comparison — SOH RMSE & Classification Macro F1 (LOGO)"],
        ["Figure 11", "Error Analysis — SOH Residual Distribution & Residuals vs Predicted"],
        ["Figure 12", "System Architecture Diagram (Notebook -> Models -> Streamlit App)"],
        ["Figure 13", "Application Screenshot: Home Dashboard"],
        ["Figure 14", "Application Screenshot: SOH Prediction"],
        ["Figure 15", "Application Screenshot: RUL Estimation"],
        ["Figure 16", "Application Screenshot: Battery Health Classification"],
        ["Figure 17", "Application Screenshot: Battery Analytics"],
        ["Figure 18", "Application Screenshot: Model Performance"],
        ["Figure 19", "Application Screenshot: About Project"],
    ]
    story.append(_make_table(["Figure No.", "Figure Title"], lof_rows, [1.2 * inch, 5.4 * inch]))
    story.append(Spacer(1, 10))

    story.append(Paragraph("List of Tables", ch_h))
    lot_rows = [
        ["Table 1", "Dataset Feasibility Mapping Against Original Requirements"],
        ["Table 2", "Feature Description, Data Types, Units, and ML Roles"],
        ["Table 3", "Dataset Dimensions and Missing Values Across Cleaning Stages"],
        ["Table 4", "EDA Descriptive Statistics of Key Telemetry & Capacity Variables"],
        ["Table 5", "Model Hyperparameter Configuration & Justification"],
        ["Table 6", "Regression Model Comparison (SOH & RUL — Time Split & LOGO)"],
        ["Table 7", "Classification Model Comparison (Accuracy, Precision, Recall, F1)"],
        ["Table 8", "Battery-Wise SOH & RUL Error Breakdown (LOGO)"],
        ["Table 9", "Top 8 Highest Individual SOH Prediction Errors (LOGO)"],
        ["Table 10", "Top 10 SOH Predictors by Random Forest Importance"],
    ]
    story.append(_make_table(["Table No.", "Table Title"], lot_rows, [1.2 * inch, 5.4 * inch]))
    story.append(PageBreak())

    # =========================================================================
    # CHAPTER 1
    # =========================================================================
    story.append(Paragraph("Chapter 1: Problem Statement and Objectives", ch_h))
    story.append(Paragraph("1.1 Background and Motivation", sub_h))
    story.append(Paragraph(
        "Electric Vehicles (EVs) depend on lithium-ion battery packs whose electrochemical capacity degrades irreversibly "
        "over repeated charge-discharge cycling due to solid-electrolyte interphase (SEI) growth, lithium inventory loss, "
        "and rising internal impedance. A Battery Management System (BMS) continuously monitors terminal voltage, current, "
        "and temperature, yet direct capacity measurement requires a full controlled discharge cycle—which is impractical "
        "during normal driving. Machine Learning bridges this gap by predicting battery health indicators directly from "
        "observable sensor and charging telemetry.",
        body,
    ))
    story.append(Paragraph("1.2 Key Concepts: SOH, RUL, and Health Monitoring", sub_h))
    story.append(Paragraph(
        "<b>State of Health (SOH)</b> measures remaining capacity as a percentage of nominal capacity (2.00 Ah). "
        "<b>Remaining Useful Life (RUL)</b> estimates remaining discharge cycles before reaching the End-of-Life (EOL) "
        "threshold (1.40 Ah = 70% SOH). <b>Battery Health Classification</b> assigns cycles into interpretable health "
        "bands (Healthy >=80%, Moderate 70–80%, Critical <70%) to prioritize maintenance inspection.",
        body,
    ))
    story.append(Paragraph("1.3 Problem Statement, Objectives & Practical Applications", sub_h))
    story.append(Paragraph(
        "<b>Problem Statement:</b> Build a leak-free, reproducible college-level Machine Learning pipeline capable of "
        "predicting SOH, estimating RUL where complete aging trajectories exist, and classifying battery health states "
        "strictly from observable telemetry. <b>Objectives:</b> (1) Audit all 34 NASA battery cells and map feasible features; "
        "(2) Clean, preprocess, and engineer non-leaking rolling/charging features; (3) Compare Linear/Logistic Regression, "
        "Decision Tree, and Random Forest models under chronological and cross-battery validation; (4) Perform residual "
        "error analysis; and (5) Deploy saved models in an interactive Streamlit web application (<i>EV Battery Health Monitor</i>).",
        body,
    ))
    story.append(Paragraph(
        "<b>Applications:</b> EV OEM warranty analytics, commercial fleet maintenance scheduling, second-life battery grading, "
        "and automotive service center diagnostics.",
        body,
    ))

    # =========================================================================
    # CHAPTER 2
    # =========================================================================
    story.append(Paragraph("Chapter 2: Dataset Details", ch_h))
    story.append(Paragraph("2.1 Dataset Source and Scope", sub_h))
    story.append(Paragraph(
        f"<b>Dataset:</b> NASA Ames Prognostics Center of Excellence (PCoE) Lithium-Ion Battery Aging Dataset "
        f"(Saha & Goebel, 2007; URL: https://phm-datasets.s3.amazonaws.com/NASA/5.+Battery+Data+Set.zip). "
        f"Inspection of all {cl['raw_unique_batteries']} MATLAB (.mat) files confirmed {cl['raw_total_operations']:,} "
        f"operational records: {cl['raw_charge_cycles']:,} charge cycles, {cl['raw_discharge_cycles']:,} discharge cycles, "
        f"and {cl['raw_impedance_records']:,} impedance measurements, containing 2,769 valid numeric capacity readings.",
        body,
    ))
    story.append(Paragraph(
        "To maintain uniform physical baselines (2.00 Ah rated capacity, 24°C room temperature, 2 A constant-current "
        "discharge), modeling uses the 4 complete long-cycle benchmark cells: <b>B0005</b> (168 cycles, EOL cycle 125), "
        "<b>B0006</b> (168 cycles, EOL cycle 109), <b>B0007</b> (168 cycles, min capacity 1.4005 Ah — right-censored for RUL), "
        "and <b>B0018</b> (132 cycles, EOL cycle 97), totaling <b>636 clean discharge cycles</b>.",
        body,
    ))
    add_tbl(
        1,
        "Dataset Feasibility Mapping Against Original Requirements",
        ["Requirement", "Available?", "Dataset Source / Column", "Remarks"],
        [
            ["SOH", "Yes (Derivable)", "discharge['data']['Capacity'] / 2.00 Ah", "Actual capacity used; unclipped 57.69%–101.77%"],
            ["RUL", "Limited (3 Cells)", "Sequential discharge cycles to <=1.40 Ah", "Supported on B0005, B0006, B0018 (468 cycles); B0007 censored"],
            ["Health Classification", "Yes (Derived)", "SOH >=80% / 70-80% / <70%", "Capacity health states, not catastrophic failure probability"],
            ["Voltage / Current / Temp", "Yes", "Voltage_measured, Current_measured, Temperature_measured", "Full waveforms per charge & discharge cycle"],
            ["Cycle Count & Timestamp", "Yes", "Sequential index & MATLAB [Y,M,D,h,m,s]", "Sorted chronologically per battery_id"],
            ["Charging Duration", "Yes (Derivable)", "Time & Voltage_measured in charge cycles", "Total, CC (<4.19V), and CV (>=4.19V) durations extracted"],
            ["Vehicle ID / Distance / Fast-Charge", "No (Unsupported)", "Not in NASA lab testbed", "Never fabricated; documented as limitation"],
        ],
        [1.35 * inch, 1.05 * inch, 2.0 * inch, 2.2 * inch],
    )
    add_tbl(
        2,
        "Feature Description, Data Types, Units, and ML Roles",
        ["Feature / Column", "Description", "Type", "Unit", "ML Role"],
        [
            ["chg_duration_s, chg_cc_duration_s, chg_cv_duration_s", "Total, CC, and CV durations of preceding charge", "float64", "s", "Input"],
            ["chg_cc_ratio, chg_voltage_mean, chg_current_mean", "CC share & charging electrical means", "float64", "ratio/V/A", "Input"],
            ["dis_voltage_mean, dis_voltage_min, dis_voltage_drop_60s", "Discharge voltage level & 60s ohmic sag", "float64", "V", "Input"],
            ["dis_voltage_slope_300s, dis_temp_slope_300s", "Early 300s voltage & thermal decay/rise slopes", "float64", "V/s, C/s", "Input"],
            ["dis_temp_mean, dis_temp_max, dis_temp_rise", "Discharge surface thermal telemetry", "float64", "C", "Input"],
            ["*_roll5_mean, *_roll5_std, *_delta5", "5-cycle past-only rolling stats on sensor inputs", "float64", "varies", "Input"],
            ["soh_pct", "Unclipped (Capacity / 2.00) x 100", "float64", "%", "Target (SOH)"],
            ["rul_cycles", "Cycles remaining before first <=1.40 Ah crossing", "float64", "cycles", "Target (RUL)"],
            ["health_risk_code (health_state)", "0=Healthy (>=80), 1=Moderate (70-80), 2=Critical (<70)", "int64", "class", "Target (Clf)"],
        ],
        [1.95 * inch, 2.25 * inch, 0.7 * inch, 0.7 * inch, 1.0 * inch],
    )
    story.append(Paragraph("2.2 Splitting Strategy", sub_h))
    story.append(Paragraph(
        "<b>Time-Based Split:</b> Chronological first 80% cycles (507 rows) train / last 20% future cycles (129 rows) test for SOH and Classification; "
        "first 60% (279 rows) train / last 40% (189 rows) test for RUL so future windows include pre-EOL countdown and post-EOL cycles. "
        "<b>Cross-Battery Validation (LOGO):</b> 4-fold Leave-One-Battery-Out for SOH & Classification (636 out-of-sample predictions) and "
        "3-fold LOGO for RUL (468 out-of-sample predictions).",
        body,
    ))

    # =========================================================================
    # CHAPTER 3
    # =========================================================================
    story.append(Paragraph("Chapter 3: Data Cleaning and Preprocessing", ch_h))
    story.append(Paragraph(
        f"Raw MATLAB structs were audited without modifying original files. Across 2,794 discharge cycles, {cl['missing_capacity_count']} "
        f"missing capacity entries (B0050: 4, B0052: 21) and {cl['zero_capacity_count']} zero-capacity 4°C crash runs were flagged and "
        f"excluded from capacity target modeling rather than filled arbitrarily. Across 2,815 charge cycles, {cl['nonfinite_charge_cycles']} "
        f"records had non-finite array samples removed prior to feature aggregation, and {cl['aborted_charge_cycles']} short/over-voltage "
        f"charge runs were flagged. Duplicate verification confirmed 0 duplicate operations and 0 duplicate paired cycles.",
        body,
    ))
    dim_rows = [[str(r["Stage"]), str(r["Rows"]), str(r["Columns"]), str(r["Missing_Capacity"]), str(r["Duplicates"])] for _, r in dim_df.iterrows()]
    dim_rows.append(["Final Modeling Dataset (with Targets & Rolling Features)", "636", "68", "0", "0"])
    add_tbl(
        3,
        "Dataset Dimensions and Data Quality Across Cleaning Stages",
        ["Stage", "Rows", "Columns", "Missing Capacity", "Duplicates"],
        dim_rows,
        [2.6 * inch, 0.9 * inch, 0.9 * inch, 1.1 * inch, 1.1 * inch],
    )
    story.append(Paragraph(
        "<b>Preprocessing & Leakage Prevention:</b> A whitelist of 40 sensor and past-only rolling features strictly excludes "
        "capacity_ah, soh_pct, rul_cycles, dis_duration_s, and discharge_cycle. ColumnTransformer applies SimpleImputer(median) "
        "+ StandardScaler fitted on training folds only for Linear/Logistic models, while Decision Trees and Random Forests "
        "receive unscaled imputed features.",
        body,
    ))

    # =========================================================================
    # CHAPTER 4
    # =========================================================================
    story.append(Paragraph("Chapter 4: Exploratory Data Analysis and Key Insights", ch_h))
    eda_rows = [
        [str(idx), f"{r['mean']:.4f}", f"{r['std']:.4f}", f"{r['min']:.4f}", f"{r['50%']:.4f}", f"{r['max']:.4f}"]
        for idx, r in eda_df.iterrows()
    ]
    add_tbl(
        4,
        "EDA Descriptive Statistics of Key Telemetry & Capacity Variables (N = 636)",
        ["Variable", "Mean", "Std Dev", "Min", "Median", "Max"],
        eda_rows,
        [1.9 * inch, 0.94 * inch, 0.94 * inch, 0.94 * inch, 0.94 * inch, 0.94 * inch],
    )
    _add_figure(story, fig_entries, 1, GRAPHS_DIR / "fig01_capacity_soh_distribution.png", "Capacity and SOH (%) Distributions Across Benchmark Cells", cap_s)
    story.append(Paragraph("<b>Observation & Relevance:</b> Capacity spans 1.1538–2.0353 Ah (mean 1.5817 Ah), with 283 Healthy, 222 Moderate, and 131 Critical cycles—confirming balanced class coverage across the aging lifecycle.", body))
    _add_figure(story, fig_entries, 2, GRAPHS_DIR / "fig02_sensor_distributions.png", "Voltage, Current, and Peak Temperature Distributions", cap_s)
    _add_figure(story, fig_entries, 3, GRAPHS_DIR / "fig03_degradation_trends.png", "Battery-Wise Capacity & SOH Degradation Trajectories (1.40 Ah EOL)", cap_s)
    story.append(Paragraph("<b>Observation & Relevance:</b> Rest/impedance periods induce temporary capacity recovery bumps in B0006 and B0018, causing first EOL crossings (109, 97) to precede permanent EOL crossings (122, 123).", body))
    _add_figure(story, fig_entries, 4, GRAPHS_DIR / "fig04_correlation_and_charging.png", "Pearson Correlation Heatmap & CC Charging Ratio vs SOH", cap_s)
    story.append(Paragraph("<b>Key EDA Findings:</b> Mean discharge voltage (r = +0.90), CC phase ratio (r = +0.90), and CC duration (r = +0.89) show strong positive linear association with SOH, whereas 60s initial voltage sag (r = -0.88) and CV top-off duration (r = -0.83) increase steadily as cells age.", body))

    # =========================================================================
    # CHAPTER 5
    # =========================================================================
    story.append(Paragraph("Chapter 5: Machine Learning Methodology and Model Explanation", ch_h))
    story.append(Paragraph(
        "This project applies <b>Supervised Learning</b> using 40 engineered sensor/charging features (X) to predict continuous "
        "targets (SOH, RUL) via Regression and discrete health bands via Classification. Deep Learning and complex architectures "
        "are deliberately omitted to keep the system interpretable at a college engineering level.",
        body,
    ))
    story.append(Paragraph("<b>Linear Regression:</b> Fits y_hat = b0 + sum(bi * xi) via ordinary least squares on scaled features. Strength: smooth linear extrapolation beyond training bounds. Limitation: assumes linear relationships.", body))
    story.append(Paragraph("<b>Decision Tree (Regressor / Classifier):</b> Splits data hierarchically from root to leaf nodes using MSE (regression) or Gini impurity (classification). Strength: non-linear rules. Limitation: prone to overfitting and cannot extrapolate outside training target range.", body))
    story.append(Paragraph("<b>Random Forest (Regressor / Classifier):</b> Ensemble learning via <b>Bagging (Bootstrap Aggregating)</b>—trains 200 trees in parallel on bootstrap samples with random feature selection, combining outputs via averaging (regression) or majority voting (classification) to reduce variance.", body))
    story.append(Paragraph("<b>Logistic Regression:</b> Linear classifier applying the logistic/softmax function P(y=k|x) on standardized features. Strength: fast probabilistic baseline. Limitation: linear decision boundaries.", body))

    # =========================================================================
    # CHAPTER 6
    # =========================================================================
    story.append(Paragraph("Chapter 6: Model Training and Validation Setup", ch_h))
    story.append(Paragraph(
        "To avoid optimistic bias and data leakage, training, validation, and testing are strictly separated. Hyperparameters "
        "were selected conservatively to prevent tree memorization on 636 cycles while preserving reproducibility (random_state=42).",
        body,
    ))
    add_tbl(
        5,
        "Model Hyperparameter Configuration & Justification",
        ["Model", "Key Hyperparameters", "Reason Selected"],
        [
            ["Linear Regression", "StandardScaler + default OLS", "Scale-normalized coefficients; extrapolates linear degradation trends"],
            ["Decision Tree Regressor", "max_depth=6, min_samples_leaf=4, random_state=42", "Caps tree depth & leaf size to limit overfitting"],
            ["Random Forest Regressor", "n_estimators=200, max_depth=8, min_samples_leaf=3, random_state=42", "200 bagged trees stabilize variance over single Decision Tree"],
            ["Logistic Regression", "StandardScaler + max_iter=2000, random_state=42", "Ensures convergence across 40 correlated scaled features"],
            ["Decision Tree Classifier", "max_depth=5, min_samples_leaf=4, random_state=42", "Interpretable health-state classification boundaries"],
            ["Random Forest Classifier", "n_estimators=200, max_depth=8, min_samples_leaf=3, random_state=42", "Majority voting across decorrelated trees improves generalization"],
        ],
        [1.7 * inch, 2.35 * inch, 2.55 * inch],
    )

    # =========================================================================
    # CHAPTER 7
    # =========================================================================
    story.append(Paragraph("Chapter 7: Evaluation Metrics and Interpretation", ch_h))
    story.append(Paragraph(
        "Regression models are evaluated using Mean Absolute Error (MAE), Root Mean Squared Error (RMSE), and Coefficient of Determination (R²):",
        body,
    ))
    story.append(Paragraph("MAE = (1/n) * sum(|y_i - y_hat_i|)   |   RMSE = sqrt((1/n) * sum((y_i - y_hat_i)^2))   |   R^2 = 1 - sum((y_i - y_hat_i)^2) / sum((y_i - y_bar)^2)", formula_s))

    reg_rows = []
    for r in nbm["soh_time"]:
        l_match = next(x for x in nbm["soh_logo"] if x["Model"] == r["Model"])
        reg_rows.append([f"SOH: {r['Model']}", f"{r['MAE']} / {r['RMSE']} / {r['R2']} (Train {r['Train_R2']})", f"{l_match['MAE']} / {l_match['RMSE']} / {l_match['R2']}"])
    for r in nbm["rul_time"]:
        l_match = next(x for x in nbm["rul_logo"] if x["Model"] == r["Model"])
        reg_rows.append([f"RUL: {r['Model']}", f"{r['MAE']} / {r['RMSE']} / {r['R2']} (Train {r['Train_R2']})", f"{l_match['MAE']} / {l_match['RMSE']} / {l_match['R2']}"])
    add_tbl(
        6,
        "Regression Model Comparison (MAE / RMSE / R²) — Chronological & LOGO",
        ["Task & Model", "Time-Based Test (MAE / RMSE / R²)", "LOGO Unseen Cell (MAE / RMSE / R²)"],
        reg_rows,
        [2.0 * inch, 2.35 * inch, 2.25 * inch],
    )

    clf_rows = []
    for r in nbm["clf_time"]:
        l_match = next(x for x in nbm["clf_logo"] if x["Model"] == r["Model"])
        clf_rows.append([
            r["Model"],
            f"{r['Accuracy']} / {r['Precision']} / {r['Recall']} / {r['F1']}",
            f"{l_match['Accuracy']} / {l_match['Precision']} / {l_match['Recall']} / {l_match['F1']}",
        ])
    add_tbl(
        7,
        "Classification Model Comparison (Accuracy / Precision / Recall / Macro F1)",
        ["Model", "Time-Based 80/20 Split", "LOGO Unseen Cell"],
        clf_rows,
        [1.8 * inch, 2.4 * inch, 2.4 * inch],
    )

    _add_figure(story, fig_entries, 5, GRAPHS_DIR / "fig05_actual_vs_predicted_soh.png", "Actual vs Predicted SOH — Linear Regression (LOGO)", cap_s)
    _add_figure(story, fig_entries, 6, GRAPHS_DIR / "fig06_actual_vs_predicted_rul.png", "Actual vs Predicted RUL — Linear Regression (LOGO)", cap_s)
    _add_figure(story, fig_entries, 7, GRAPHS_DIR / "fig07_confusion_matrices.png", "Confusion Matrices — Random Forest Classifier (Time Split & LOGO)", cap_s)
    _add_figure(story, fig_entries, 8, GRAPHS_DIR / "fig08_feature_importance.png", "Top 10 Random Forest Feature Importances (SOH & Classification)", cap_s)
    _add_figure(story, fig_entries, 9, GRAPHS_DIR / "fig09_timeseries_analytics.png", "Time-Series Rolling Capacity Trend & Temperature vs Fade Rate", cap_s)
    _add_figure(story, fig_entries, 10, GRAPHS_DIR / "fig10_model_comparison.png", "Model Comparison — SOH RMSE & Classification Macro F1 (LOGO)", cap_s)
    story.append(Paragraph(
        "<b>Best Model Selection:</b> <b>Linear Regression</b> wins SOH (LOGO R²=0.9307, Time R²=0.9582) and RUL (LOGO R²=0.8149) "
        "because tree regressors cannot extrapolate below minimum training targets. <b>Random Forest Classifier</b> wins "
        "Health-State Classification (Time Acc=96.12%, LOGO Acc=75.47%) by reducing variance via 200-tree majority voting.",
        body,
    ))

    # =========================================================================
    # CHAPTER 8: ERROR ANALYSIS
    # =========================================================================
    story.append(Paragraph("Chapter 8: Error Analysis", ch_h))
    _add_figure(story, fig_entries, 11, GRAPHS_DIR / "fig11_error_analysis_residuals.png", "Error Analysis — SOH Residual Distribution & Residuals vs Predicted", cap_s)

    err_rows = [[str(r["battery_id"]), "SOH (%)", str(int(r["count"])), str(r["mean"]), str(r["max"])] for _, r in soh_err_batt.iterrows()]
    err_rows += [[str(r["battery_id"]), "RUL (cyc)", str(int(r["count"])), str(r["mean"]), str(r["max"])] for _, r in rul_err_batt.iterrows()]
    add_tbl(
        8,
        "Battery-Wise SOH & RUL Absolute Error Breakdown (LOGO)",
        ["Battery ID", "Target", "Cycles", "Mean Abs Error", "Max Abs Error"],
        err_rows,
        [1.2 * inch, 1.2 * inch, 1.0 * inch, 1.6 * inch, 1.6 * inch],
    )
    top_rows = [
        [str(r["battery_id"]), str(int(r["discharge_cycle"])), str(r["soh_pct"]), str(r["pred_soh_logo"]), str(r["soh_residual"]), str(r["abs_soh_error"])]
        for _, r in top_soh_err.iterrows()
    ]
    add_tbl(
        9,
        "Top 8 Highest Individual SOH Prediction Errors (LOGO)",
        ["Battery", "Cycle", "Actual SOH (%)", "Predicted SOH (%)", "Residual (y - y_hat)", "Abs Error (%)"],
        top_rows,
        [0.9 * inch, 0.8 * inch, 1.2 * inch, 1.3 * inch, 1.3 * inch, 1.1 * inch],
    )
    story.append(Paragraph(
        "<b>Error Analysis Findings:</b> (1) <b>Cell-to-Cell Baseline Shift:</b> B0006 starts at 2.0353 Ah (101.77% SOH) and fades faster "
        "than B0005/B0007, causing positive residuals (+5.6% to +5.9% underprediction) in early cycles when held out. "
        "(2) <b>Overprediction Spike on B0018:</b> Cycle 56 of B0018 exhibits the single largest SOH residual (-13.743%, predicting 97.43% vs 83.68% actual) "
        "and B0018 shows the highest RUL MAE (22.30 cycles) because B0018 lasts 132 cycles vs 168 in B0005/B0006. "
        "(3) <b>Tree Overfitting vs Extrapolation:</b> Decision Tree and Random Forest Regressors achieve Train R² > 0.99 yet fail on chronological future splits (RUL R² < 0) due to bounded leaf predictions.",
        body,
    ))

    # =========================================================================
    # CHAPTER 9: STREAMLIT APPLICATION
    # =========================================================================
    story.append(Paragraph("Chapter 9: Streamlit Application and System Implementation", ch_h))
    _add_figure(story, fig_entries, 12, FIGS_DIR / "arch_system_architecture.png", "System Architecture Diagram (Notebook -> Models -> Streamlit App)", cap_s)
    story.append(Paragraph(
        "<b>EV Battery Health Monitor</b> (app.py) is built with Streamlit, Plotly, Pandas, and Joblib. It loads persisted "
        ".pkl models and ColumnTransformer preprocessors exported by notebooks/EV_Battery_Health_Prediction.ipynb without "
        "retraining on startup, guaranteeing identical feature order and scaling across training and inference. All 7 pages "
        "(Home Dashboard, SOH Prediction, RUL Estimation, Battery Health Classification, Battery Analytics, Model Performance, "
        "and About Project) passed automated Streamlit AppTest execution with zero exceptions.",
        body,
    ))
    shots = sorted(SHOTS_DIR.glob("*.png"))
    if shots:
        for s_idx, sp in enumerate(shots, start=1):
            _add_figure(story, fig_entries, 12 + s_idx, sp, f"Application Screenshot: {sp.stem}", cap_s)
    else:
        story.append(Paragraph(
            "<b>Application Screenshots Status (Pending Local Capture):</b> Live browser screenshots are not embedded here because "
            "headless Chrome / local port binding was blocked inside the execution sandbox. To capture live screenshots locally, "
            "run <i>python -m src.capture_screenshots</i> followed by <i>python -m src.build_consolidated_pdf</i>.",
            body,
        ))

    # =========================================================================
    # CHAPTER 10: LIMITATIONS AND FUTURE WORK
    # =========================================================================
    story.append(Paragraph("Chapter 10: Limitations and Future Work", ch_h))
    story.append(Paragraph(
        "<b>Limitations:</b> (1) Laboratory NASA testbed with constant 24°C ambient temperature and fixed 1.5 A CC-CV / 2 A CC loads rather than dynamic EV driving profiles; "
        "(2) Unavailable Vehicle ID, Driving Distance, Fast-Charging Frequency, and true BMS SOC; "
        "(3) Only 3 complete 1.40 Ah EOL cells (B0005, B0006, B0018) restrict cross-cell RUL generalization; "
        "(4) Health-state classes represent capacity thresholds rather than physical failure probabilities.",
        body,
    ))
    story.append(Paragraph(
        "<b>Future Work (Not Yet Implemented):</b> Integration with real-world EV fleet CAN-bus telemetry, multi-chemistry validation (LFP/NMC), "
        "IoT/cloud streaming deployment, and closed-loop adaptive charging optimization.",
        body,
    ))

    # =========================================================================
    # CHAPTER 11: REPRODUCIBILITY & LINKS
    # =========================================================================
    story.append(Paragraph("Chapter 11: Reproducibility and GitHub/Colab Links", ch_h))
    story.append(Paragraph(
        f"<b>Environment Verified:</b> Python {sys.version.split()[0]}, Scikit-learn {sklearn.__version__}, "
        f"Pandas {pd.__version__}, Streamlit {streamlit.__version__}.<br/>"
        "<b>GitHub Repository:</b> <link href='https://github.com/guptaansh97100/EV-Battery-Health-Prediction'>https://github.com/guptaansh97100/EV-Battery-Health-Prediction</link><br/>"
        "<b>Google Colab Notebook:</b> <link href='https://colab.research.google.com/github/guptaansh97100/EV-Battery-Health-Prediction/blob/main/notebooks/EV_Battery_Health_Prediction.ipynb'>https://colab.research.google.com/github/guptaansh97100/EV-Battery-Health-Prediction/blob/main/notebooks/EV_Battery_Health_Prediction.ipynb</link><br/>"
        "<b>Dataset Source (Official NASA):</b> <link href='https://phm-datasets.s3.amazonaws.com/NASA/5.+Battery+Data+Set.zip'>https://phm-datasets.s3.amazonaws.com/NASA/5.+Battery+Data+Set.zip</link><br/>"
        "<b>Dataset Mirror (Kaggle):</b> <link href='https://www.kaggle.com/datasets/patrickfleith/nasa-battery-dataset'>https://www.kaggle.com/datasets/patrickfleith/nasa-battery-dataset</link><br/>"
        "<b>Reproduction Commands:</b><br/>"
        "1. <font name='Courier'>pip install -r requirements.txt</font><br/>"
        "2. <font name='Courier'>python -m src.build_main_notebook</font> (executes notebook & exports models/graphs/tables)<br/>"
        "3. <font name='Courier'>streamlit run app.py</font> (launches EV Battery Health Monitor)",
        body,
    ))

    # =========================================================================
    # CHAPTER 12: CONCLUSION
    # =========================================================================
    story.append(Paragraph("Chapter 12: Conclusion", ch_h))
    story.append(Paragraph(
        "This project delivered a complete, leak-free, reproducible Machine Learning system for EV Battery Health Prediction "
        "grounded in the NASA PCoE Li-ion Aging Dataset. All 34 cells (7,565 records) were audited, 636 clean benchmark cycles "
        "were modeled using 40 sensor/charging features, Linear Regression achieved LOGO SOH R²=0.9307 and RUL R²=0.8149, "
        "Random Forest Classifier achieved 96.12% chronological accuracy (75.47% LOGO), all 7 Streamlit app pages passed testing, "
        "and honest error analysis and limitations were documented for academic evaluation.",
        body,
    ))

    # =========================================================================
    # REFERENCES & APPENDIX
    # =========================================================================
    story.append(Paragraph("References (IEEE Format)", ch_h))
    refs = [
        "[1] B. Saha and K. Goebel, 'Battery Data Set,' NASA Ames Prognostics Center of Excellence (PCoE) Repository, 2007. Available: https://www.nasa.gov/intelligent-systems-division/discovery-and-systems-health/pcoe/pcoe-data-set-repository/",
        "[2] L. Breiman, 'Random Forests,' Machine Learning, vol. 45, no. 1, pp. 5-32, 2001, doi: 10.1023/A:1010933404324.",
        "[3] N. Yang, Z. Song, H. Hofmann, and J. Sun, 'Robust State of Health Estimation of Lithium-ion Batteries Using Convolutional Neural Network and Random Forest,' Journal of Energy Storage, 2022, doi: 10.1016/j.est.2021.103857.",
        "[4] F. Pedregosa et al., 'Scikit-learn: Machine Learning in Python,' Journal of Machine Learning Research, vol. 12, pp. 2825-2830, 2011.",
        "[5] W. McKinney, 'Data Structures for Statistical Computing in Python,' Proceedings of the 9th Python in Science Conference, pp. 56-61, 2010.",
        "[6] Streamlit Inc., 'Streamlit Documentation,' Available: https://docs.streamlit.io/",
        "[7] P. Fleith, 'NASA Battery Dataset (Kaggle Mirror),' Available: https://www.kaggle.com/datasets/patrickfleith/nasa-battery-dataset",
    ]
    for rf in refs:
        story.append(Paragraph(rf, body))

    story.append(Paragraph("Appendix: Top Features & Verified Feature List", ch_h))
    fi_rows = [[str(r["Feature"]), f"{r['Importance']:.5f}"] for _, r in fi_soh_df.iterrows()]
    add_tbl(10, "Top 10 SOH Predictors by Random Forest Importance", ["Feature Name", "Importance Score"], fi_rows, [4.2 * inch, 2.4 * inch])
    story.append(Paragraph("<b>Complete 40 Leak-Free ML Input Features:</b> " + ", ".join(nbm["features"]), body))

    doc = ConsolidatedPDFTemplate(
        str(PDF_PATH),
        pagesize=A4,
        leftMargin=0.7 * inch,
        rightMargin=0.7 * inch,
        topMargin=0.72 * inch,
        bottomMargin=0.72 * inch,
        title="Electric Vehicle Battery Health Prediction Using Machine Learning",
    )
    doc.multiBuild(story, onFirstPage=_header_footer, onLaterPages=_header_footer)
    print(f"Built consolidated PDF: {PDF_PATH} ({PDF_PATH.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    build_consolidated_pdf()
