"""Build the ~50-Page Master Study, Code Explanation, ML Concepts & 230 Viva Q&A PDF:
documentation/EV_Battery_Health_Master_Study_And_Viva_Guide.pdf
"""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any

import pandas as pd
from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    Image as RLImage,
    PageBreak,
    Paragraph,
    Preformatted,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)
from reportlab.platypus.tableofcontents import TableOfContents

from src.viva_bank import VIVA_CATEGORIES

OUT_PDF = Path("documentation/EV_Battery_Health_Master_Study_And_Viva_Guide.pdf")
GRAPHS_DIR = Path("results/graphs")
FIGS_DIR = Path("reports/figures")
TABLES_DIR = Path("results/tables")
SHOTS_DIR = Path("screenshots")


class MasterGuideTemplate(SimpleDocTemplate):
    def afterFlowable(self, flowable):
        if isinstance(flowable, Paragraph):
            text = flowable.getPlainText()
            if flowable.style.name == "PartH":
                self.notify("TOCEntry", (0, text, self.page))
            elif flowable.style.name == "SecH":
                self.notify("TOCEntry", (1, text, self.page))


def _header_footer(canvas, doc):
    canvas.saveState()
    if doc.page > 1:
        canvas.setFont("Helvetica", 8)
        canvas.setFillColor(colors.HexColor("#475569"))
        canvas.drawString(0.65 * inch, A4[1] - 0.42 * inch, "EV Battery Health Prediction — Complete Master Study & Viva Guide")
        canvas.drawString(0.65 * inch, 0.42 * inch, "Code Walkthrough + ML Theory + Dataset Analysis + 230 Viva Q&A")
        canvas.drawRightString(A4[0] - 0.65 * inch, 0.42 * inch, f"Page {doc.page}")
        canvas.setStrokeColor(colors.HexColor("#cbd5e1"))
        canvas.line(0.65 * inch, A4[1] - 0.48 * inch, A4[0] - 0.65 * inch, A4[1] - 0.48 * inch)
        canvas.line(0.65 * inch, 0.54 * inch, A4[0] - 0.65 * inch, 0.54 * inch)
    canvas.restoreState()


def _tbl(headers: list[str], rows: list[list[Any]], widths: list[float] | None = None) -> Table:
    th = ParagraphStyle("TH", fontName="Helvetica-Bold", fontSize=8.0, leading=10, textColor=colors.HexColor("#0f172a"))
    td = ParagraphStyle("TD", fontName="Helvetica", fontSize=7.8, leading=9.8, textColor=colors.HexColor("#1e293b"))
    data = [[Paragraph(html.escape(str(h)), th) for h in headers]]
    for r in rows:
        data.append([Paragraph(html.escape(str(c)), td) for c in r])
    avail = A4[0] - 1.3 * inch
    if widths is None:
        widths = [avail / len(headers)] * len(headers)
    t = Table(data, colWidths=widths, repeatRows=1)
    t.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#dbeafe")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f8fafc")]),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#94a3b8")),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("TOPPADDING", (0, 0), (-1, -1), 3.5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 3.5),
                ("LEFTPADDING", (0, 0), (-1, -1), 4),
                ("RIGHTPADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )
    return t


def _add_img(story: list[Any], path: Path, caption: str, cap_style: ParagraphStyle, max_h_in: float = 3.1) -> None:
    if not path.exists():
        return
    with PILImage.open(path) as im:
        w_px, h_px = im.size
    max_w = 6.5 * inch
    max_h = max_h_in * inch
    scale = min(max_w / w_px, max_h / h_px)
    story.append(RLImage(str(path), width=w_px * scale, height=h_px * scale))
    story.append(Paragraph(caption, cap_style))
    story.append(Spacer(1, 5))


def _wrap_code(src: str, max_chars: int = 92) -> str:
    wrapped: list[str] = []
    for line in src.splitlines():
        if len(line) <= max_chars:
            wrapped.append(line)
        else:
            while len(line) > max_chars:
                wrapped.append(line[:max_chars])
                line = "    " + line[max_chars:]
            wrapped.append(line)
    return "\n".join(wrapped)


def build_master_pdf() -> None:
    OUT_PDF.parent.mkdir(parents=True, exist_ok=True)

    ops_df = pd.read_csv("data/processed/cleaned_all_operations.csv")
    valid_dis_df = pd.read_csv("data/processed/cleaned_all_valid_discharges.csv")
    with open("data/processed/cleaning_stats.json", "r", encoding="utf-8") as fp:
        cl = json.load(fp)
    with open("data/processed/eda_stats.json", "r", encoding="utf-8") as fp:
        ed = json.load(fp)
    with open("results/metrics/notebook_summary_metrics.json", "r", encoding="utf-8") as fp:
        nbm = json.load(fp)

    eda_df = pd.read_csv(TABLES_DIR / "eda_descriptive_statistics.csv")
    soh_err_batt = pd.read_csv(TABLES_DIR / "soh_error_by_battery.csv")
    rul_err_batt = pd.read_csv(TABLES_DIR / "rul_error_by_battery.csv")
    top_soh_err = pd.read_csv(TABLES_DIR / "top_soh_errors.csv")
    fi_soh_df = pd.read_csv(TABLES_DIR / "feature_importance_soh.csv").head(15)

    styles = getSampleStyleSheet()
    cover_t = ParagraphStyle("CT", fontName="Helvetica-Bold", fontSize=21, leading=26, alignment=1, textColor=colors.HexColor("#1e3a8a"), spaceAfter=12)
    cover_s = ParagraphStyle("CS", fontName="Helvetica", fontSize=11.5, leading=15, alignment=1, textColor=colors.HexColor("#334155"), spaceAfter=10)
    part_h = ParagraphStyle("PartH", fontName="Helvetica-Bold", fontSize=15, leading=19, spaceBefore=10, spaceAfter=6, textColor=colors.HexColor("#1e3a8a"))
    sec_h = ParagraphStyle("SecH", fontName="Helvetica-Bold", fontSize=11.5, leading=14.5, spaceBefore=8, spaceAfter=4, textColor=colors.HexColor("#0f172a"))
    body = ParagraphStyle("Body", fontName="Helvetica", fontSize=9.6, leading=13.5, spaceAfter=5.5, textColor=colors.HexColor("#1e293b"))
    code_s = ParagraphStyle("CodeB", fontName="Courier", fontSize=7.2, leading=9.2, backColor=colors.HexColor("#f1f5f9"), leftIndent=6, rightIndent=6, spaceBefore=4, spaceAfter=6)
    cap_s = ParagraphStyle("Cap", fontName="Helvetica-Oblique", fontSize=8.5, leading=10.5, alignment=1, spaceAfter=5, textColor=colors.HexColor("#334155"))
    qa_q = ParagraphStyle("QAQ", fontName="Helvetica-Bold", fontSize=9.3, leading=12.5, spaceBefore=4, spaceAfter=1.5, textColor=colors.HexColor("#0f172a"))
    qa_a = ParagraphStyle("QAA", fontName="Helvetica", fontSize=9.0, leading=12.2, leftIndent=12, spaceAfter=4, textColor=colors.HexColor("#334155"))
    toc0 = ParagraphStyle("TOC0", fontName="Helvetica-Bold", fontSize=9.5, leading=12, spaceAfter=3)
    toc1 = ParagraphStyle("TOC1", fontName="Helvetica", fontSize=8.6, leading=10.8, leftIndent=14, spaceAfter=2)

    toc = TableOfContents()
    toc.levelStyles = [toc0, toc1]
    story: list[Any] = []

    # =========================================================================
    # COVER PAGE + TOC
    # =========================================================================
    story.append(Spacer(1, 0.9 * inch))
    story.append(Paragraph("COMPLETE MASTER STUDY GUIDE, CODE WALKTHROUGH & VIVA HANDBOOK", cover_s))
    story.append(Spacer(1, 0.1 * inch))
    story.append(Paragraph("Electric Vehicle Battery Health Prediction Using Machine Learning", cover_t))
    story.append(Paragraph(
        "In-Depth Engineering Problems & Solutions | Full 34-Cell NASA Dataset Analysis | Complete ML & Ensemble Concepts | "
        "Module-by-Module Code Walkthrough | 230 Viva & Interview Questions with Answers",
        cover_s,
    ))
    story.append(Spacer(1, 0.4 * inch))
    story.append(_tbl(
        ["Handbook Module", "What You Will Master Inside"],
        [
            ["Part 1: Problems & Solutions", "Every raw data bug, physics constraint, leakage trap, and technical fix encountered"],
            ["Part 2: Complete Dataset Audit", "Full 34-cell NASA PCoE breakdown (7,565 ops), benchmark cohort (636 cycles), & all EDA plots"],
            ["Part 3: ML Concepts Textbook", "Supervised Learning, Linear/Logistic Regression, Decision Trees, Random Forest, Bagging, Bias-Variance, Time-Series, & Metrics"],
            ["Part 4: Full Code Walkthrough", "Verbatim code + line-by-line explanations for data_cleaning, preprocessing, features, targets, models, app.py, & tests"],
            ["Part 5: Results & App Walkthrough", "Verified out-of-sample metrics, residual error analysis, and all 7 live Streamlit screenshots"],
            ["Part 6: 230 Viva Questions & Answers", "10 themed categories covering tricky, twisted, conceptual, mathematical, and code-level viva questions"],
            ["Author & Repository", "Ansh Gupta (ansh.gupta_cs25@gla.ac.in) | https://github.com/guptaansh97100/EV-Battery-Health-Prediction"],
            ["Google Colab Notebook", "https://colab.research.google.com/github/guptaansh97100/EV-Battery-Health-Prediction/blob/main/notebooks/EV_Battery_Health_Prediction.ipynb"],
        ],
        [2.0 * inch, 4.7 * inch],
    ))
    story.append(PageBreak())

    story.append(Paragraph("Table of Contents", part_h))
    story.append(toc)
    story.append(PageBreak())

    # =========================================================================
    # PART 1: PROBLEMS ENCOUNTERED & SOLUTIONS IMPLEMENTED
    # =========================================================================
    story.append(Paragraph("Part 1: Engineering Problems Faced & Solutions Implemented", part_h))
    story.append(Paragraph("1.1 Core Domain Problem: Why EV Battery Health Prediction Is Hard", sec_h))
    story.append(Paragraph(
        "Lithium-ion cells power Electric Vehicles, yet capacity fade cannot be measured directly during daily driving because "
        "measuring Ampere-hours (Ah) requires discharging a cell completely from 100% down to cutoff voltage under controlled current. "
        "Instead, Battery Management Systems (BMS) observe terminal voltage, current, surface temperature, and charging behaviour. "
        "Our goal is to map those indirect sensor signatures to State of Health (SOH %), Remaining Useful Life (RUL cycles to 1.40 Ah EOL), "
        "and actionable Health-State categories (Healthy, Moderate, Critical) without cheating or leaking target data.",
        body,
    ))
    story.append(Paragraph("1.2 Real Technical Problems We Faced & Exactly How We Solved Them", sec_h))
    probs = [
        ["1. Empty MATLAB Arrays (B0050, B0052)", "scipy.io.loadmat(..., simplify_cells=True) crashed on empty Capacity arrays with truth-value ambiguity.", "Used simplify_cells=False, checked arr.size > 0 & np.isfinite(arr[0]), and flagged 25 missing capacities honestly."],
        ["2. ComplexWarning on EIS Impedance", "Re and Rct fields in impedance sweeps store complex numbers; float() cast discarded imaginary parts with warnings.", "Loaded raw complex arrays and explicitly extracted np.real(arr[0]) before finiteness checks."],
        ["3. Aborted Trailing Charge Cycles", "B0005/06/07 ended with a 12.7s aborted charge (5 samples, ~5V) after the final discharge.", "Flagged charge cycles with <20 samples, duration <60s, or Vmax >4.5V and paired discharges only with valid preceding charge cycles."],
        ["4. Mixed ISO Timestamp Precision", "pd.to_datetime() threw ValueError because some cycles had microseconds and others had exact integer seconds.", "Used pd.to_datetime(col, format='ISO8601') and microsecond rollover handling in parse_timestamp()."],
        ["5. Physical Target Leakage Trap", "At constant 2A discharge, Capacity ≈ 2A * dis_duration_s. Including dis_duration_s gave fake R^2=0.9999.", "Explicitly blocked capacity_ah, soh_pct, rul_cycles, dis_duration_s, discharge_cycle via FORBIDDEN_LEAKAGE_COLS assert."],
        ["6. B0007 Near-EOL Censoring", "B0007 reached 1.4005 Ah at cycle 166—0.0005 Ah shy of 1.40 Ah EOL—so it has no true EOL crossing.", "Kept B0007 right-censored (NaN RUL) for RUL training while keeping all 168 cycles for SOH and Classification."],
        ["7. First vs Permanent EOL (Recovery)", "Rest/EIS pauses caused B0006 and B0018 to dip <=1.40 Ah (cycles 109, 97) then recover briefly until cycles 122, 123.", "Tracked both first_eol_cycle and permanent_eol_cycle transparently in target_creation.py."],
        ["8. RUL 80/20 Split Zero-Variance Bug", "At 80% of cycles (cycle 134), all 3 EOL cells had already passed EOL, leaving RUL=0 for every test row (R^2=0).", "Used chronological 60/40 split for RUL so the future test window includes active countdown (RUL>0) plus post-EOL."],
        ["9. Tree Extrapolation Failure", "Decision Tree & Random Forest Regressors got Train R^2>0.99 yet failed chronological future splits (RUL R^2<0).", "Demonstrated why bounded tree leaves cannot extrapolate below min(y_train) and selected Linear Regression for SOH & RUL."],
        ["10. Chrome Skeleton Screenshots", "Plain Chrome --screenshot captured 8 KB loading skeletons before Streamlit WebSocket hydration completed.", "Built a Chrome DevTools Protocol (websockets) runner polling document.body.innerText.length to capture full 105-164 KB renders."],
    ]
    story.append(_tbl(["Problem Encountered", "Root Cause", "Implemented Engineering Solution"], probs, [1.85 * inch, 2.35 * inch, 2.5 * inch]))
    story.append(Spacer(1, 6))
    _add_img(story, FIGS_DIR / "arch_system_architecture.png", "Diagram 1: End-to-End System Architecture (Raw NASA Data -> Cleaning -> Notebook/Models -> Streamlit App)", cap_s, 2.7)
    _add_img(story, FIGS_DIR / "arch_ml_workflow.png", "Diagram 2: Sequential 9-Stage Machine Learning Workflow Flowchart", cap_s, 2.5)
    _add_img(story, FIGS_DIR / "arch_data_to_model_pipeline.png", "Diagram 3: Anti-Leakage Dataset-to-Model Pipeline", cap_s, 2.5)

    # =========================================================================
    # PART 2: COMPLETE 34-CELL DATASET AUDIT & EDA
    # =========================================================================
    story.append(PageBreak())
    story.append(Paragraph("Part 2: Complete NASA Dataset Analysis (All 34 Cells + Benchmark)", part_h))
    story.append(Paragraph("2.1 Full 34-Battery Cell-by-Cell Audit Table", sec_h))
    story.append(Paragraph(
        f"Every single cell in the NASA archive was parsed and audited: {cl['raw_unique_batteries']} cells, "
        f"{cl['raw_total_operations']:,} operations ({cl['raw_charge_cycles']:,} charge, {cl['raw_discharge_cycles']:,} discharge, "
        f"{cl['raw_impedance_records']:,} impedance), {cl['missing_capacity_count']} missing capacities, and {cl['zero_capacity_count']} zero-capacity crash runs.",
        body,
    ))

    cell_rows = []
    for bid, grp in ops_df.groupby("battery_id"):
        n_chg = int((grp["operation_type"] == "charge").sum())
        n_dis = int((grp["operation_type"] == "discharge").sum())
        n_imp = int((grp["operation_type"] == "impedance").sum())
        temps = sorted(set(round(float(x), 1) for x in grp["ambient_temp_c"].dropna()))
        vsub = valid_dis_df[valid_dis_df["battery_id"] == bid]
        c0 = f"{vsub['capacity_ah'].iloc[0]:.3f}" if len(vsub) else "-"
        cmin = f"{vsub['capacity_ah'].min():.3f}" if len(vsub) else "-"
        role = "Benchmark Model" if bid in ("B0005", "B0006", "B0007", "B0018") else "Audited Only (Diff Temp/Load/Short)"
        cell_rows.append([bid, str(len(grp)), f"{n_chg}/{n_dis}/{n_imp}", str(temps), f"{c0} / {cmin}", role])

    story.append(_tbl(["Cell", "Ops", "Chg/Dis/Imp", "Ambient T (C)", "C_start / C_min (Ah)", "Modeling Status"], cell_rows, [0.55 * inch, 0.45 * inch, 0.95 * inch, 1.05 * inch, 1.25 * inch, 2.45 * inch]))
    story.append(Spacer(1, 6))

    story.append(Paragraph("2.2 Descriptive Statistics & Key EDA Visualizations", sec_h))
    eda_rows = [[str(idx), f"{r['mean']:.4f}", f"{r['std']:.4f}", f"{r['min']:.4f}", f"{r['50%']:.4f}", f"{r['max']:.4f}"] for idx, r in eda_df.iterrows()]
    story.append(_tbl(["Feature (Benchmark N=636)", "Mean", "Std Dev", "Min", "Median", "Max"], eda_rows, [2.0 * inch, 0.94 * inch, 0.94 * inch, 0.94 * inch, 0.94 * inch, 0.94 * inch]))
    story.append(Spacer(1, 5))

    _add_img(story, GRAPHS_DIR / "fig01_capacity_soh_distribution.png", "EDA Figure 1: Capacity & SOH (%) Distributions (Healthy=283, Moderate=222, Critical=131)", cap_s)
    _add_img(story, GRAPHS_DIR / "fig02_sensor_distributions.png", "EDA Figure 2: Mean Voltage, Mean Current, and Peak Temperature Distributions", cap_s)
    _add_img(story, GRAPHS_DIR / "fig03_degradation_trends.png", "EDA Figure 3: Battery-Wise Capacity & SOH Fade Curves with 1.40 Ah EOL Line", cap_s)
    _add_img(story, GRAPHS_DIR / "fig04_correlation_and_charging.png", "EDA Figure 4: Correlation Heatmap & Charging CC Ratio vs SOH", cap_s)
    _add_img(story, FIGS_DIR / "12_battery_wise_cycle_distribution.png", "EDA Figure 5: Operational Record Breakdown Across All 34 NASA Cells (7,565 Records)", cap_s)

    # =========================================================================
    # PART 3: COMPLETE ML & DATA SCIENCE CONCEPTS TEXTBOOK
    # =========================================================================
    story.append(PageBreak())
    story.append(Paragraph("Part 3: Every Machine Learning Concept Explained in Detail", part_h))

    concepts = [
        ("3.1 Supervised Learning: Features (X), Targets (y) & Generalization",
         "In Supervised Learning, an algorithm learns a mathematical mapping y_hat = f(X) from labeled historical examples. "
         "Here, X is our 40-column matrix of observable charging and discharge sensor summaries (never containing capacity or SOH), "
         "and y is the ground-truth label we want to predict: continuous soh_pct (SOH regression), continuous rul_cycles (RUL regression), "
         "or discrete health_risk_code in {0, 1, 2} (classification). Training data teaches model weights; unseen Test data (future cycles or "
         "held-out cells) measures Model Generalization—how accurately the model performs on new batteries it has never seen."),
        ("3.2 Data Cleaning, SimpleImputer & StandardScaler",
         "Real sensor data has missing values, unit scale differences, and potential glitches. SimpleImputer(strategy='median') replaces "
         "any missing numerical feature with the training-set median—safe against skewed readings. StandardScaler transforms each feature "
         "using z = (x - mu_train) / sigma_train so features in seconds (~10,000 s) and slopes (~0.0002 V/s) live on comparable scales. "
         "Crucially: (1) scalers MUST be fitted on training folds only to prevent test-distribution leakage; (2) Decision Trees and Random Forests "
         "split on monotonic thresholds (x <= c), so scaling is unnecessary and intentionally skipped for tree models."),
        ("3.3 Linear Regression (Ordinary Least Squares)",
         "Linear Regression models a continuous target as a weighted linear sum: y_hat = b_0 + b_1*x_1 + ... + b_40*x_40. "
         "Training minimizes the Residual Sum of Squares (MSE): L = (1/n) * sum((y_i - y_hat_i)^2). "
         "Each coefficient b_j measures how much SOH or RUL changes per 1-standard-deviation rise in feature j, holding other features constant. "
         "Strength: because the hyperplane is unbounded, Linear Regression smoothly extrapolates downward as batteries age past training cycles "
         "(achieving SOH LOGO R^2 = 0.9307 and Time 80/20 R^2 = 0.9582). Limitation: cannot natively bend around steep non-linear knee points."),
        ("3.4 Logistic Regression (Multinomial Softmax Classifier)",
         "Despite its name, Logistic Regression is a linear classification algorithm. For binary classification it passes z = w^T x + b through "
         "the Sigmoid function P(y=1|x) = 1 / (1 + e^-z) to squeeze outputs into valid probabilities [0, 1]. For our 3 classes (Healthy=0, Moderate=1, Critical=2), "
         "Scikit-learn uses the Multinomial Softmax extension P(y=k|x) = e^(z_k) / sum_j(e^(z_j)), minimizing Categorical Cross-Entropy (Log-Loss). "
         "Setting max_iter=2000 guarantees L-BFGS convergence on our 40 standardized features."),
        ("3.5 Decision Tree (Regressor & Classifier)",
         "A Decision Tree is a flowchart of nested if-else threshold rules. Every tree has: (1) a Root Node holding all training rows, "
         "(2) internal Decision Nodes that split data into left/right branches (e.g., chg_cv_duration_s_roll5_mean <= 8150), and "
         "(3) Leaf Nodes outputting the final prediction. For Classification, splits minimize Gini Impurity G = 1 - sum(p_k^2) (or Entropy H = -sum(p_k log2 p_k)); "
         "G = 0 means a completely pure leaf. For Regression, splits minimize weighted variance (MSE) and each leaf outputs the average y_train inside that leaf. "
         "Key Limitation: because every leaf outputs a training-sample average, Decision Trees CANNOT extrapolate outside [min(y_train), max(y_train)]! "
         "On our 60/40 RUL chronological split where training RUL >= 18, trees predicted ~19 even when true future RUL reached 0 (R^2 = -14.53)."),
        ("3.6 Ensemble Learning, Bagging & Random Forest (Bias-Variance Trade-Off)",
         "A single deep Decision Tree has low bias but very high variance—small changes in training rows flip top splits completely. "
         "Ensemble Learning ('Wisdom of the Crowd') combines many models so errors cancel out. Random Forest is a Homogeneous Ensemble using Bagging (Bootstrap Aggregating): "
         "(1) Bootstrap Sampling draws N rows WITH replacement from the training set (~63.2% unique rows per sample) to create 200 distinct datasets; "
         "(2) 200 Decision Trees train independently in parallel; "
         "(3) Random Feature Selection evaluates only a random subset of features at each split, decorrelating trees so one strong feature doesn't dominate every tree; "
         "(4) Aggregation uses Averaging (Regression) or Majority Voting / averaged probabilities (Classification). "
         "Bias-Variance Trade-off: Total Error = Bias^2 + Variance + Noise. Bagging keeps Bias low while cutting Variance sharply—raising LOGO classification accuracy "
         "from 73.74% (single Decision Tree) to 75.47% (Random Forest) and Time-Split accuracy from 90.70% to 96.12%!"),
        ("3.7 Time-Series Analytics & Leakage-Free Validation",
         "Battery aging is sequential over time. Key practices implemented: converting MATLAB date arrays to datetime, sorting chronologically per battery_id, "
         "computing 5-cycle past-only rolling means/stds and lag-4 deltas (delta5 = x(t) - x(t-4)) strictly inside groupby('battery_id'), and NEVER using random shuffling. "
         "We validate with both Chronological Future Splits (80/20 SOH & Classification; 60/40 RUL) and Leave-One-Battery-Out (LOGO) across unseen cells."),
        ("3.8 Evaluation Metrics & Error Analysis Theory",
         "Regression: MAE = (1/n) sum|y - y_hat| (average error in % or cycles); MSE = (1/n) sum(y - y_hat)^2; RMSE = sqrt(MSE) (penalizes large errors); "
         "MAPE = (100/n) sum|(y - y_hat)/y| (computed only on RUL > 0 to avoid divide-by-zero); R^2 = 1 - SS_res / SS_tot (negative if worse than predicting the mean!). "
         "Classification: Accuracy = correct / total; Precision = TP / (TP + FP) (false alarm control); Recall = TP / (TP + FN) (catching degraded batteries!); "
         "F1 = 2*P*R/(P+R); Confusion Matrix breaks down per-class errors. Residuals e_i = y_i - y_hat_i reveal underprediction (e > 0) vs overprediction (e < 0)."),
    ]
    for title, txt in concepts:
        story.append(Paragraph(title, sec_h))
        story.append(Paragraph(txt, body))

    # =========================================================================
    # PART 4: COMPLETE CODE WALKTHROUGH (MODULE BY MODULE)
    # =========================================================================
    story.append(PageBreak())
    story.append(Paragraph("Part 4: Complete Source Code Walkthrough (Actual Files Explained)", part_h))
    story.append(Paragraph(
        "Every Python script in this project is documented below directly from the live repository files so you can explain any function or line during your viva.",
        body,
    ))

    code_modules = [
        ("4.1 src/data_cleaning.py — Raw .mat Parsing, Cleaning, Sorting & Pairing",
         "Loads all 34 .mat files with simplify_cells=False, converts timestamps, handles 25 missing capacities and 19 zero-capacity runs, "
         "cleans non-finite sensor arrays, flags 37 aborted charges, extracts Re/Rct real parts, pairs discharges with preceding valid charges, "
         "and saves cleaned_all_operations.csv, cleaned_all_valid_discharges.csv, cleaned_benchmark_cycles.csv, and sensor_timeseries.csv.",
         "src/data_cleaning.py"),
        ("4.2 src/preprocessing.py — Anti-Leakage Whitelist & ColumnTransformer Pipelines",
         "Defines the 40-feature whitelist (SENSOR_BASE_FEATURES + rolling/delta names), asserts zero overlap with FORBIDDEN_LEAKAGE_COLS, "
         "builds separate linear (imputer + StandardScaler) and tree (imputer only) pipelines, and implements chronological_battery_split().",
         "src/preprocessing.py"),
        ("4.3 src/feature_engineering.py — Rolling Statistics, Lag Deltas & Fade Rate",
         "Reads cleaned_benchmark_cycles.csv, sorts chronologically by (battery_id, discharge_cycle), computes 5-cycle past-only rolling mean/std "
         "and lag-4 delta5 for 6 core sensor signals, plus analytics-only capacity fade columns excluded from ML inputs.",
         "src/feature_engineering.py"),
        ("4.4 src/target_creation.py — SOH, First vs Permanent EOL RUL & Health Classes",
         "Computes unclipped SOH = (capacity_ah / 2.00) * 100, maps Healthy/Moderate/Critical classes, identifies both first_eol_cycle and "
         "permanent_eol_cycle at <=1.40 Ah, leaves B0007 unlabeled for RUL, and exports battery_modeling_dataset.csv.",
         "src/target_creation.py"),
        ("4.5 src/soh_model.py, src/rul_model.py & src/classification_model.py — Training & Saving",
         "Train Linear/Logistic Regression, Decision Tree, and Random Forest pipelines under Time-Based and LOGO splits, log MSE/MAE/RMSE/MAPE/R2 "
         "and Classification metrics, and persist best models + preprocessors into models/*.pkl.",
         "src/soh_model.py"),
        ("4.6 src/rul_model.py — RUL Pipeline on Validated EOL Cells",
         "Filters strictly to labeled EOL cells (B0005, B0006, B0018 = 468 rows), runs chronological 60/40 and 3-fold LOGO evaluation, and saves rul_model.pkl + rul_preprocessor.pkl.",
         "src/rul_model.py"),
        ("4.7 src/classification_model.py — Health-State Classification Pipeline",
         "Trains Logistic Regression, Decision Tree Classifier, and Random Forest Classifier (200 trees) on 3 health states, computes confusion matrices and reports, and saves classification_model.pkl.",
         "src/classification_model.py"),
        ("4.8 src/recommendations.py — Data-Grounded Charging & Maintenance Advisor",
         "Generates CRITICAL/WARNING/TIP/NORMAL recommendations strictly from predicted SOH/RUL, peak temperature, CC ratio, CV duration, and 60s voltage drop.",
         "src/recommendations.py"),
        ("4.9 app.py — 7-Page EV Battery Health Monitor Streamlit Application",
         "Loads frozen .pkl models and preprocessors with @st.cache_resource and @st.cache_data, supports ?page= query deep-linking, and serves all 7 interactive pages.",
         "app.py"),
        ("4.10 tests/test_end_to_end.py — Automated End-to-End Verification Suite",
         "Verifies executed notebook cells, zero leakage, .pkl inference, 11 graphs, 13 tables, consolidated PDF, 7 screenshots, and all 7 Streamlit pages via AppTest.",
         "tests/test_end_to_end.py"),
    ]

    for heading, desc, fpath in code_modules:
        story.append(Paragraph(heading, sec_h))
        story.append(Paragraph(desc, body))
        src_text = Path(fpath).read_text(encoding="utf-8")
        story.append(Preformatted(_wrap_code(src_text), code_s))

    # =========================================================================
    # PART 5: VERIFIED RESULTS, ERROR ANALYSIS & APP SCREENSHOTS
    # =========================================================================
    story.append(PageBreak())
    story.append(Paragraph("Part 5: Verified Results, Error Analysis & Live App Screenshots", part_h))
    reg_rows = []
    for r in nbm["soh_time"]:
        lm = next(x for x in nbm["soh_logo"] if x["Model"] == r["Model"])
        reg_rows.append([f"SOH: {r['Model']}", f"MAE={r['MAE']}%, RMSE={r['RMSE']}%, R2={r['R2']} (Train {r['Train_R2']})", f"MAE={lm['MAE']}%, RMSE={lm['RMSE']}%, R2={lm['R2']}"])
    for r in nbm["rul_time"]:
        lm = next(x for x in nbm["rul_logo"] if x["Model"] == r["Model"])
        reg_rows.append([f"RUL: {r['Model']}", f"MAE={r['MAE']}, RMSE={r['RMSE']}, R2={r['R2']} (Train {r['Train_R2']})", f"MAE={lm['MAE']}, RMSE={lm['RMSE']}, R2={lm['R2']}"])
    story.append(_tbl(["Task & Model", "Time-Based Test", "LOGO Unseen Cell"], reg_rows, [1.85 * inch, 2.55 * inch, 2.3 * inch]))
    story.append(Spacer(1, 5))

    clf_rows = []
    for r in nbm["clf_time"]:
        lm = next(x for x in nbm["clf_logo"] if x["Model"] == r["Model"])
        clf_rows.append([r["Model"], f"Acc={r['Accuracy']}, P={r['Precision']}, R={r['Recall']}, F1={r['F1']}", f"Acc={lm['Accuracy']}, P={lm['Precision']}, R={lm['Recall']}, F1={lm['F1']}"])
    story.append(_tbl(["Classifier", "Time-Based 80/20", "LOGO Unseen Cell"], clf_rows, [1.8 * inch, 2.45 * inch, 2.45 * inch]))
    story.append(Spacer(1, 6))

    _add_img(story, GRAPHS_DIR / "fig05_actual_vs_predicted_soh.png", "Result Plot 1: Actual vs Predicted SOH (Linear Regression — LOGO)", cap_s)
    _add_img(story, GRAPHS_DIR / "fig06_actual_vs_predicted_rul.png", "Result Plot 2: Actual vs Predicted RUL (Linear Regression — LOGO)", cap_s)
    _add_img(story, GRAPHS_DIR / "fig07_confusion_matrices.png", "Result Plot 3: Confusion Matrices — Random Forest Classifier", cap_s)
    _add_img(story, GRAPHS_DIR / "fig08_feature_importance.png", "Result Plot 4: Top 10 Random Forest Feature Importances", cap_s)
    _add_img(story, GRAPHS_DIR / "fig10_model_comparison.png", "Result Plot 5: Model Comparison (SOH RMSE & Classification Macro F1)", cap_s)
    _add_img(story, GRAPHS_DIR / "fig11_error_analysis_residuals.png", "Result Plot 6: Residual Distribution & Residuals vs Predicted SOH", cap_s)

    err_rows = [[str(r["battery_id"]), "SOH (%)", str(int(r["count"])), str(r["mean"]), str(r["max"])] for _, r in soh_err_batt.iterrows()]
    err_rows += [[str(r["battery_id"]), "RUL (cyc)", str(int(r["count"])), str(r["mean"]), str(r["max"])] for _, r in rul_err_batt.iterrows()]
    story.append(_tbl(["Cell", "Target", "Cycles", "Mean Abs Error", "Max Abs Error"], err_rows, [1.1 * inch, 1.2 * inch, 1.0 * inch, 1.7 * inch, 1.7 * inch]))
    story.append(Spacer(1, 5))
    top_rows = [[str(r["battery_id"]), str(int(r["discharge_cycle"])), str(r["soh_pct"]), str(r["pred_soh_logo"]), str(r["soh_residual"]), str(r["abs_soh_error"])] for _, r in top_soh_err.iterrows()]
    story.append(_tbl(["Cell", "Cycle", "Actual SOH", "Pred SOH", "Residual", "Abs Error"], top_rows, [0.8 * inch, 0.7 * inch, 1.3 * inch, 1.3 * inch, 1.3 * inch, 1.3 * inch]))
    story.append(Spacer(1, 5))
    fi_rows = [[str(r["Feature"]), f"{r['Importance']:.5f}"] for _, r in fi_soh_df.iterrows()]
    story.append(_tbl(["Top 15 SOH Features (Random Forest)", "Importance"], fi_rows, [4.5 * inch, 2.2 * inch]))
    story.append(Spacer(1, 6))

    for sp in sorted(SHOTS_DIR.glob("*.png")):
        _add_img(story, sp, f"Live App Screenshot: {sp.stem.replace('_', ' ').title()}", cap_s, 3.0)

    # =========================================================================
    # PART 6: 230 VIVA QUESTIONS & ANSWERS
    # =========================================================================
    story.append(PageBreak())
    story.append(Paragraph("Part 6: 230 Comprehensive Viva & Interview Questions with Answers", part_h))
    story.append(Paragraph(
        "Covers every angle an external examiner, guide, or interviewer can ask—conceptual, mathematical, twisted ('ghuma-fira ke'), "
        "dataset edge cases, leakage traps, metric anomalies, and code-level implementation.",
        body,
    ))

    q_counter = 0
    for cat_title, qa_list in VIVA_CATEGORIES:
        story.append(Paragraph(cat_title, sec_h))
        for q_txt, a_txt in qa_list:
            q_counter += 1
            story.append(Paragraph(f"Q{q_counter}. {html.escape(q_txt)}", qa_q))
            story.append(Paragraph(f"<b>Ans:</b> {html.escape(a_txt)}", qa_a))

    doc = MasterGuideTemplate(
        str(OUT_PDF),
        pagesize=A4,
        leftMargin=0.65 * inch,
        rightMargin=0.65 * inch,
        topMargin=0.65 * inch,
        bottomMargin=0.65 * inch,
        title="EV Battery Health Prediction — Master Study Guide & 230 Viva Q&A",
    )
    doc.multiBuild(story, onFirstPage=_header_footer, onLaterPages=_header_footer)
    print(f"Built Master Guide PDF: {OUT_PDF} ({OUT_PDF.stat().st_size / 1024:.1f} KB) | Viva Questions: {q_counter}")


if __name__ == "__main__":
    build_master_pdf()
