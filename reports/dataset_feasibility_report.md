# Stage 1 & 2: Dataset Inspection and Feasibility Report

**Project Title:** Electric Vehicle Battery Health Prediction  
**Primary Dataset:** NASA Ames Prognostics Center of Excellence (PCoE) Lithium-Ion Battery Aging Dataset (`data/raw/extracted/5. Battery Data Set/`)  
**Inspection Date:** 2026-11-25  

---

## 1. Existing Project Folder Inspection Summary

Inspection of `c:\Users\acer\Desktop\EVIntelligence` revealed:
- **Raw Data (`data/raw/`):**
  - `nasa_battery.zip` (199.9 MB) and extracted directory `data/raw/extracted/5. Battery Data Set/` containing **34 `.mat` battery files** (`B0005.mat` through `B0056.mat`) and NASA `README*.txt` documentation files.
- **Pre-existing Prototype Files (from initial setup prior to Master Prompt):**
  - `src/parse_nasa_data.py`, `src/feature_engineering.py`, `src/train_models.py`, `src/recommendations.py`
  - `data/processed/battery_cycles.csv`, `battery_features.csv`, `sensor_timeseries.csv`, and split prediction CSVs (currently covering 4 batteries: `B0005`, `B0006`, `B0007`, `B0018`)
  - `models/` (`soh_model.joblib`, `rul_model.joblib`, `risk_model.joblib`, `model_metrics.json`)
  - `app.py`, `README.md`, `requirements.txt`
- **Installed Python Packages:** `python 3.10.0`, `pandas`, `numpy`, `scipy`, `scikit-learn`, `matplotlib`, `seaborn`, `plotly`, `streamlit`, `joblib`, `reportlab`, `PIL` (`Pillow`), `nbformat`.
- **Packages Missing (needed later for Stage 14 DOCX/PDF/Screenshots):** `python-docx` (`docx`) is not yet installed; `reportlab` and `Pillow` are installed.

---

## 2. Verified NASA Dataset Counts (All 34 `.mat` Files)

All 34 MATLAB files were inspected directly from `data/raw/extracted/5. Battery Data Set/`:

| Metric | Expected (Part 3) | Verified from Raw `.mat` Files | Match |
|---|---:|---:|---|
| Unique battery cells | 34 | **34** (`B0005`–`B0056`) | Exact |
| Total operational records | 7,565 | **7,565** | Exact |
| Charge cycles | 2,815 | **2,815** | Exact |
| Discharge cycles | 2,794 | **2,794** | Exact |
| Impedance records | 1,956 | **1,956** | Exact |
| Valid numeric `Capacity` values | 2,769 | **2,769** | Exact |
| Missing/empty `Capacity` entries | 25 | **25** (`B0050`: 4 missing, `B0052`: 21 missing) | Exact |
| Zero (`0.0 Ah`) `Capacity` entries | — | **19** (cold-chamber crashed runs in `B0042`–`B0054`) | Verified |
| Charge records with non-finite (`NaN`/`Inf`) arrays | — | **75** (0 in discharge, 0 in impedance) | Verified |

### Schema Verified Inside Raw `.mat` Files
- **Cycle Metadata:** `type` (`charge`, `discharge`, `impedance`), `ambient_temperature` (°C), `time` (`[Year, Month, Day, Hour, Minute, Second]`).
- **`charge` Data Arrays:** `Voltage_measured`, `Current_measured`, `Temperature_measured`, `Current_charge`, `Voltage_charge`, `Time`.
- **`discharge` Data Arrays:** `Voltage_measured`, `Current_measured`, `Temperature_measured`, `Current_load`, `Voltage_load`, `Time`, `Capacity`.
- **`impedance` Data Arrays:** `Sense_current`, `Battery_current`, `Current_ratio`, `Battery_impedance`, `Rectified_Impedance`, `Re`, `Rct`.

### Experimental Groups Across the 34 Cells
1. **Batch 1 (`B0005`, `B0006`, `B0007`, `B0018`, 24°C, 2A CC discharge):** Complete long-cycle aging records (`168`, `168`, `168`, `132` discharge cycles). Rated capacity = **2.00 Ah**, EOL criterion = **1.40 Ah** (30% fade).
   - `B0005` crosses `<= 1.40 Ah` at discharge cycle **125** (`C0=1.8565 Ah`, `min=1.2875 Ah`).
   - `B0006` crosses `<= 1.40 Ah` at discharge cycle **109** (`C0=2.0353 Ah`, `min=1.1538 Ah`).
   - `B0018` crosses `<= 1.40 Ah` at discharge cycle **97** (`C0=1.8550 Ah`, `min=1.3411 Ah`).
   - `B0007` reaches `1.4005 Ah` at discharge cycle **166** (never strictly crosses `<= 1.40 Ah`; right-censored for strict EOL RUL).
2. **Batch 2 (`B0025`–`B0028`, 24°C, 4A 50% duty square-wave load):** Only `28` discharge cycles each; minimum capacities stay `1.39–1.77 Ah` (short tests, incomplete EOL trajectories).
3. **Batch 3 (`B0029`–`B0032`, 43°C, 4A discharge):** `40` discharge cycles each; capacities stay `1.56–1.67 Ah` (never reach 1.40 Ah EOL).
4. **Batch 4 (`B0033`–`B0041`, mixed 24°C/44°C/4°C & mixed loads 1A/2A/4A):** Initial capacities start artificially low (`0.056–1.002 Ah`) or change temperature/load mid-test.
5. **Batch 5 (`B0042`–`B0056`, 4°C cold ambient & software crashes):** Contains `0.0 Ah` crashed discharge cycles, empty `Capacity` arrays (`B0050`, `B0052`), and software crash interruptions.

---

## 3. Original ODF Requirement Mapping

| Original ODF Feature / Task | NASA Dataset Column / Record | Status | Availability & Engineering Note |
|---|---|---|---|
| **Vehicle ID** | None | **Unsupported** | Laboratory cell testbed has no vehicle IDs (will not be fabricated). |
| **Battery ID** | Filename / struct key (`B0005`–`B0056`) | **Available** | 34 unique cell identifiers directly available. |
| **Timestamp** | `cycle['time']` (`[Y,M,D,h,m,s]`) | **Available** | Exact operation start datetime for all 7,565 records. |
| **Battery Voltage** | `Voltage_measured`, `Voltage_charge`, `Voltage_load` | **Available** | Full time-series per charge/discharge cycle. |
| **Battery Current** | `Current_measured`, `Current_charge`, `Current_load` | **Available** | Full time-series per charge/discharge cycle. |
| **Battery Temperature** | `Temperature_measured`, `ambient_temperature` | **Available** | Cell surface temperature waveform + chamber temp (°C). |
| **State of Charge (SOC)** | Not explicitly logged | **Derivable (Cycle-Level Proxy Only)** | Relative cycle discharge SOC (`0–100%`) can be derived via coulomb integration within a cycle (`∫|I|dt / Q_cycle`), distinct from real-world EV dashboard SOC. |
| **Charge Cycle Count** | Sequential `charge` / `discharge` index per cell | **Derivable** | Sequential cycle numbering per battery after chronological sorting. |
| **Charging Duration** | `Time` array inside `charge` cycles | **Derivable** | Total charge duration, CC phase duration (`V < 4.19V`), and CV phase duration (`V >= 4.19V`). |
| **Fast-Charging Frequency** | None | **Unsupported** | All cells use uniform `1.5 A` CC-CV charging; no fast-charging events exist. |
| **Driving Distance** | None | **Unsupported** | Static bench testbed; no odometer or driving distance exists. |
| **Battery Capacity** | `discharge['data']['Capacity']` | **Available** | 2,769 valid numeric capacity measurements (Ah). |
| **State of Health (SOH)** | `Capacity / 2.00 * 100` | **Derivable (Target)** | Computed from actual measured capacity vs `2.00 Ah` nominal rated capacity. |
| **RUL Prediction** | Sequential cycles until `Capacity <= 1.40 Ah` | **Supported (Limited)** | Complete run-to-failure EOL crossings verified for `B0005`, `B0006`, `B0018` (`B0007` near-EOL at `1.4005 Ah`). |
| **Battery Failure Risk** | Derived `Healthy / Moderate / Critical` SOH bands | **Derived Health-State** | Represents capacity-based health states (`>=80%`, `70–80%`, `<70%`), NOT catastrophic failure prediction. |

---

## 4. Feasibility Assessment

- **SOH Prediction (Regression):** **Genuinely Supported.** All valid discharge cycles across the cleaned NASA dataset contain measured capacity and sensor waveforms (`Voltage_measured`, `Current_measured`, `Temperature_measured`) plus paired preceding `charge` metrics. To maintain consistent physical baselines without target leakage, `B0005`, `B0006`, `B0007`, `B0018` (636 cycles at 24°C, 2A load) provide a clean core modeling benchmark, while all 34 cells (2,794 discharge / 7,565 total records) are inspected and cleaned in Stages 3–5.
- **RUL Prediction (Regression):** **Partially / Strictly Supported on Complete EOL Histories.** Only **3 batteries (`B0005`, `B0006`, `B0018`)** complete clean 2.0 Ah-to-1.40 Ah run-to-failure trajectories under consistent room-temperature 2A cycling (`468` discharge cycles total). Training RUL strictly on these verified EOL cells—while documenting `B0007` (`min=1.4005 Ah`) and small sample size limitations—prevents fabricated labels.
- **Battery Health-State Classification:** **Genuinely Supported** as derived SOH threshold classes (`Healthy >= 80%`, `Moderate 70–80%`, `Critical < 70%`). Must be clearly documented as health-state classification rather than catastrophic failure prediction.
- **Time-Series Analytics:** **Genuinely Supported** via chronological timestamps, cycle-indexed degradation trajectories, rolling averages, lag features, and time-based validation splits.

---

## 5. Recommended Preprocessing & Modeling Plan

1. **Data Cleaning (Stage 3):** Inspect all 7,565 operational records across 34 cells; flag/handle the 25 missing `Capacity` entries (`B0050`, `B0052`), 19 zero-capacity crash cycles, and 75 charge records with non-finite sensor points; verify duplicates; convert timestamps to `datetime`; sort chronologically per battery.
2. **Preprocessing Pipeline (Stage 4):**
   - Separate clean analytical master dataset (all 34 cells) and validated 2.0 Ah 24°C modeling cohort (`B0005`, `B0006`, `B0007`, `B0018` — and verify whether any other 24°C cells are valid or excluded with justification).
   - `ColumnTransformer` + `Pipeline` with `SimpleImputer(strategy="median")`, `StandardScaler` **only** for Linear Regression / Logistic Regression (no unnecessary scaling for Decision Trees / Random Forest), chronological + Leave-One-Battery-Out splits, and strict leakage prevention (no `Capacity`, `SOH`, `RUL`, or `dis_duration_s` inside `X`).
3. **Algorithms (College-Level, Part 2 & 9):**
   - **Regression (SOH & RUL):** `Linear Regression`, `Decision Tree Regressor`, `Random Forest Regressor`.
   - **Classification (Health State):** `Logistic Regression`, `Decision Tree Classifier`, `Random Forest Classifier`.
   - **Ensemble & Time-Series Concepts:** Bagging, Bootstrap Sampling, Random Feature Subspaces, Majority Voting / Averaging, Bias-Variance Trade-off, Lag & Rolling Statistics, Temporal Validation.

---

## 6. Proposed Project Folder Structure

```text
EVIntelligence/
├── data/
│   ├── raw/                        # Preserved NASA zip & extracted .mat files
│   └── processed/                  # Cleaned operational summary, cycles, features, predictions
├── notebooks/                      # 01_dataset_inspection.ipynb ... 09_model_evaluation.ipynb
├── src/                            # data_cleaning.py, preprocessing.py, feature_engineering.py,
│                                   # target_creation.py, soh_model.py, rul_model.py,
│                                   # classification_model.py, evaluation.py
├── models/                         # soh_model.pkl, rul_model.pkl, classification_model.pkl,
│                                   # *_preprocessor.pkl, model_metrics.json
├── dashboard/                      # app.py + pages/ (8-page EV Battery Health Analytics Dashboard)
├── reports/
│   ├── figures/                    # All 12+ EDA & evaluation charts (PNG)
│   ├── screenshots/                # Live dashboard screenshots
│   ├── project_report/             # EV_Battery_Health_Prediction_Final_Report.{md,docx,pdf}
│   └── *_report.md                 # Stage-wise markdown reports
├── documentation/                  # ML_Concepts_Used.md, limitations_and_future_scope.md, etc.
├── requirements.txt
└── README.md
```

---

## 7. Stage-Wise Execution Plan

- **Stage 1–2 (Completed):** Inspect workspace & all 34 NASA files, verify counts, map ODF requirements, produce `reports/dataset_feasibility_report.md`.
- **Stage 3 (Data Cleaning):** Clean all 34-cell operational records (`src/data_cleaning.py`, `notebooks/01-02`), save cleaned CSVs, generate `reports/data_cleaning_report.md`.
- **Stage 4 (Preprocessing):** Build leak-free `ColumnTransformer` pipelines & chronological/battery-grouped splits (`src/preprocessing.py`), generate `reports/preprocessing_report.md`.
- **Stage 5 (EDA):** Generate all 12 required plots in `reports/figures/` and `reports/eda_report.md`.
- **Stage 6 (Feature Engineering):** Compute cycle-level, lag, rolling mean/std, charging CC/CV, and degradation rate features (`src/feature_engineering.py`), generate `reports/feature_engineering_report.md`.
- **Stage 7 (Target Creation):** Compute SOH, validated 1.40 Ah EOL RUL (`B0005`, `B0006`, `B0018`), and `Healthy / Moderate / Critical` labels (`src/target_creation.py`), generate `reports/target_creation_report.md`.
- **Stage 8–10 (Training, Evaluation & Saving):** Train & compare Linear/Logistic, Decision Tree, and Random Forest models (`src/soh_model.py`, `rul_model.py`, `classification_model.py`, `evaluation.py`), save `.pkl` models & preprocessors in `models/`, generate `reports/model_training_report.md` and `reports/model_evaluation_report.md`.
- **Stage 11–12 (Dashboard & Testing):** Build 8-page Streamlit dashboard (`dashboard/app.py` + `pages/`), run automated tests, and capture live screenshots in `reports/screenshots/`.
- **Stage 13–15 (Documentation, DOCX/PDF Report & Deployment):** Write `documentation/ML_Concepts_Used.md`, `limitations_and_future_scope.md`, complete `EV_Battery_Health_Prediction_Final_Report.{md,docx,pdf}` with real charts, metrics, and screenshots, plus deployment prep.
