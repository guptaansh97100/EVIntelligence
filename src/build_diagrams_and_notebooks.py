"""Generate architecture/workflow diagrams (PNG) and 9 Jupyter Notebooks."""

from __future__ import annotations

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import nbformat as nbf

FIG_DIR = Path("reports/figures")
NB_DIR = Path("notebooks")


def _draw_box(ax, x, y, w, h, text, fc="#eff6ff", ec="#2563eb"):
    box = FancyBboxPatch(
        (x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.02",
        facecolor=fc, edgecolor=ec, linewidth=1.6
    )
    ax.add_patch(box)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=9.5, fontweight="bold", color="#0f172a")


def _draw_arrow(ax, x1, y1, x2, y2):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="->", lw=1.8, color="#334155"))


def generate_diagrams() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Project Architecture Diagram
    fig, ax = plt.subplots(figsize=(11, 5.2))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.set_title("Project Architecture Diagram — EV Battery Health Prediction System", fontsize=13, fontweight="bold", pad=10)

    _draw_box(ax, 0.04, 0.62, 0.20, 0.22, "Raw NASA Dataset\n(34 .mat Cells,\n7,565 Operations)", "#fef3c7", "#d97706")
    _draw_box(ax, 0.29, 0.62, 0.20, 0.22, "Cleaning & Pairing\n(src/data_cleaning.py)\n2,750 Valid / 636 Bench", "#dbeafe", "#2563eb")
    _draw_box(ax, 0.54, 0.62, 0.20, 0.22, "Feature & Target Layer\n(40 Leak-Free Features,\nSOH, RUL, Health Class)", "#dbeafe", "#2563eb")
    _draw_box(ax, 0.79, 0.62, 0.18, 0.22, "ML Training Layer\n(Linear/Logistic, DT,\nRandom Forest)", "#dcfce7", "#16a34a")

    _draw_box(ax, 0.15, 0.16, 0.26, 0.24, "Saved Artifacts (models/)\nsoh_model.pkl, rul_model.pkl,\nclassification_model.pkl + Preps", "#f3e8ff", "#7c3aed")
    _draw_box(ax, 0.54, 0.16, 0.34, 0.24, "8-Page Streamlit Dashboard\n& Academic Report Engine\n(Overview, Monitoring, SOH/RUL,\nRisk, Evaluation, Downloads)", "#ffe4e6", "#e11d48")

    _draw_arrow(ax, 0.24, 0.73, 0.29, 0.73)
    _draw_arrow(ax, 0.49, 0.73, 0.54, 0.73)
    _draw_arrow(ax, 0.74, 0.73, 0.79, 0.73)
    _draw_arrow(ax, 0.88, 0.62, 0.28, 0.40)
    _draw_arrow(ax, 0.41, 0.28, 0.54, 0.28)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "arch_system_architecture.png", dpi=150)
    plt.close(fig)

    # 2. ML Workflow Flowchart
    fig, ax = plt.subplots(figsize=(11, 4.2))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.set_title("End-to-End Machine Learning Workflow Flowchart", fontsize=13, fontweight="bold", pad=10)

    steps = [
        ("1. Inspection\n34 Cells / 7,565 Ops", 0.02, 0.58),
        ("2. Cleaning\nTimestamps & Flags", 0.22, 0.58),
        ("3. EDA & Stats\n12 Figures + Heatmaps", 0.42, 0.58),
        ("4. Feature Eng.\n40 Leak-Free Inputs", 0.62, 0.58),
        ("5. Target Creation\nSOH, RUL, Class", 0.82, 0.58),
        ("6. Preprocessing\nImputer + Scaler (Lin)", 0.82, 0.14),
        ("7. Training & Val\nTime Split + LOGO", 0.55, 0.14),
        ("8. Evaluation\nMAE/RMSE/R2 & F1", 0.28, 0.14),
        ("9. Dashboard & PDF\nStreamlit + Report", 0.02, 0.14),
    ]
    for label, x, y in steps:
        _draw_box(ax, x, y, 0.16, 0.26, label)

    _draw_arrow(ax, 0.18, 0.71, 0.22, 0.71)
    _draw_arrow(ax, 0.38, 0.71, 0.42, 0.71)
    _draw_arrow(ax, 0.58, 0.71, 0.62, 0.71)
    _draw_arrow(ax, 0.78, 0.71, 0.82, 0.71)
    _draw_arrow(ax, 0.90, 0.58, 0.90, 0.40)
    _draw_arrow(ax, 0.82, 0.27, 0.71, 0.27)
    _draw_arrow(ax, 0.55, 0.27, 0.44, 0.27)
    _draw_arrow(ax, 0.28, 0.27, 0.18, 0.27)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "arch_ml_workflow.png", dpi=150)
    plt.close(fig)

    # 3. Dataset-to-Model Pipeline Diagram
    fig, ax = plt.subplots(figsize=(11, 4.4))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.set_title("Leak-Free Dataset-to-Model Pipeline Diagram", fontsize=13, fontweight="bold", pad=10)

    _draw_box(ax, 0.03, 0.55, 0.22, 0.30, "Paired Cycle Telemetry\nCharge CC/CV + Discharge\nV, I, T (No Capacity in X)", "#eff6ff", "#2563eb")
    _draw_box(ax, 0.03, 0.12, 0.22, 0.28, "Ground-Truth Targets (y)\nSOH %, RUL (1.40 Ah EOL),\nHealthy/Moderate/Critical", "#fef2f2", "#dc2626")
    _draw_box(ax, 0.32, 0.34, 0.22, 0.32, "ColumnTransformer\nMedian Imputer\n+ StandardScaler (Linear)\nNo Scaling (Trees)", "#f0fdf4", "#16a34a")
    _draw_box(ax, 0.60, 0.55, 0.18, 0.28, "SOH & RUL Models\nLinear Regression\nDecision Tree / RF", "#fffbeb", "#d97706")
    _draw_box(ax, 0.60, 0.14, 0.18, 0.28, "Risk Classifier\nLogistic Regression\nDecision Tree / RF", "#fffbeb", "#d97706")
    _draw_box(ax, 0.83, 0.34, 0.14, 0.32, "Saved .pkl\nModels &\nMetrics JSON", "#f3e8ff", "#7c3aed")

    _draw_arrow(ax, 0.25, 0.70, 0.32, 0.54)
    _draw_arrow(ax, 0.54, 0.55, 0.60, 0.68)
    _draw_arrow(ax, 0.54, 0.43, 0.60, 0.28)
    _draw_arrow(ax, 0.78, 0.68, 0.83, 0.54)
    _draw_arrow(ax, 0.78, 0.28, 0.83, 0.45)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "arch_data_to_model_pipeline.png", dpi=150)
    plt.close(fig)


def _make_nb(title: str, intro: str, code_blocks: list[str], out_name: str) -> None:
    nb = nbf.v4.new_notebook()
    cells = [nbf.v4.new_markdown_cell(f"# {title}\n\n{intro}")]
    for code in code_blocks:
        cells.append(nbf.v4.new_code_cell(code.strip()))
    nb["cells"] = cells
    with open(NB_DIR / out_name, "w", encoding="utf-8") as fp:
        nbf.write(nb, fp)


def generate_notebooks() -> None:
    NB_DIR.mkdir(parents=True, exist_ok=True)
    _make_nb(
        "01 - Dataset Inspection",
        "Inspects all 34 NASA PCoE `.mat` battery files (`7,565` operational records).",
        [
            "import os, scipy.io, numpy as np\nraw_dir = '../data/raw/extracted/5. Battery Data Set'\nmat_files = sorted(f for f in os.listdir(raw_dir) if f.endswith('.mat'))\nprint('Total .mat files:', len(mat_files))",
            "import pandas as pd\nops = pd.read_csv('../data/processed/cleaned_all_operations.csv')\nprint(ops['operation_type'].value_counts())\nprint('Unique cells:', ops['battery_id'].nunique())",
        ],
        "01_dataset_inspection.ipynb",
    )
    _make_nb(
        "02 - Data Cleaning",
        "Reviews raw quality flags, missing capacities (`B0050`, `B0052`), zero-capacity runs, and cleaned outputs.",
        [
            "import json, pandas as pd\nwith open('../data/processed/cleaning_stats.json') as f:\n    print(json.dumps(json.load(f), indent=2))",
            "bench = pd.read_csv('../data/processed/cleaned_benchmark_cycles.csv')\nprint('Clean benchmark shape:', bench.shape)\nprint(bench.groupby('battery_id')['capacity_ah'].agg(['count', 'first', 'min', 'last']))",
        ],
        "02_data_cleaning.ipynb",
    )
    _make_nb(
        "03 - Data Preprocessing",
        "Demonstrates leak-free feature list verification, `ColumnTransformer` pipelines, and chronological splitting.",
        [
            "import sys; sys.path.append('..')\nfrom src.preprocessing import get_ml_feature_columns, build_linear_preprocessor, build_tree_preprocessor\nfeats = get_ml_feature_columns()\nprint('Leak-free features:', len(feats))\nprint(build_linear_preprocessor(feats))\nprint(build_tree_preprocessor(feats))",
        ],
        "03_data_preprocessing.ipynb",
    )
    _make_nb(
        "04 - Exploratory Data Analysis",
        "Loads descriptive statistics and displays EDA correlation findings.",
        [
            "import json, pandas as pd\nwith open('../data/processed/eda_stats.json') as f:\n    eda = json.load(f)\npd.DataFrame(eda['descriptive_stats']).T",
            "pd.Series(eda['soh_correlations']).sort_values()",
        ],
        "04_exploratory_data_analysis.ipynb",
    )
    _make_nb(
        "05 - Feature Engineering",
        "Inspects engineered charging CC/CV, early voltage drop, thermal slope, and past-only rolling features.",
        [
            "import pandas as pd\ndf = pd.read_csv('../data/processed/battery_features_engineered.csv')\nprint(df.shape)\ndf[['battery_id', 'discharge_cycle', 'chg_cc_ratio', 'chg_cv_duration_s', 'dis_voltage_drop_60s', 'capacity_fade_per_cycle']].head()",
        ],
        "05_feature_engineering.ipynb",
    )
    _make_nb(
        "06 - SOH Prediction",
        "Evaluates Linear Regression, Decision Tree Regressor, and Random Forest Regressor on State of Health (SOH %).",
        [
            "import json, pandas as pd\nwith open('../models/model_metrics.json') as f:\n    m = json.load(f)\nprint('Time-Based SOH:')\npd.DataFrame(m['time_based_validation']['soh']).T",
            "print('Leave-One-Battery-Out SOH:')\npd.DataFrame(m['logo_validation']['soh']).T",
        ],
        "06_soh_prediction.ipynb",
    )
    _make_nb(
        "07 - RUL Prediction",
        "Evaluates Remaining Useful Life (`1.40 Ah` EOL threshold) across `B0005`, `B0006`, and `B0018`.",
        [
            "import json, pandas as pd\nwith open('../models/model_metrics.json') as f:\n    m = json.load(f)\npd.DataFrame(m['logo_validation']['rul']).T",
        ],
        "07_rul_prediction.ipynb",
    )
    _make_nb(
        "08 - Health-State Classification",
        "Evaluates Logistic Regression, Decision Tree Classifier, and Random Forest Classifier on `Healthy / Moderate / Critical`.",
        [
            "import json, pandas as pd\nwith open('../models/model_metrics.json') as f:\n    m = json.load(f)\npd.DataFrame(m['time_based_validation']['risk']).T[['accuracy', 'precision_macro', 'recall_macro', 'f1_macro']]",
        ],
        "08_classification.ipynb",
    )
    _make_nb(
        "09 - Model Evaluation & Comparison",
        "Compares all models, confusion matrices, and top feature importances.",
        [
            "import json, pandas as pd\nwith open('../models/model_metrics.json') as f:\n    m = json.load(f)\nprint('Best models:', m['best_models'])\npd.DataFrame(m['feature_importances']['soh']).head(10)",
        ],
        "09_model_evaluation.ipynb",
    )


if __name__ == "__main__":
    generate_diagrams()
    generate_notebooks()
    print("Generated 3 architecture diagrams and 9 notebooks.")
