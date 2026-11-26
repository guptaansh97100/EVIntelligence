# Stage 4: Data Preprocessing Report

**Script:** `src/preprocessing.py`

## 1. Selected Preprocessing Techniques & Rationale

| Step | Technique Used | Rationale |
|---|---|---|
| **1. Feature Selection** | Explicit 40-feature whitelist (`SENSOR_BASE_FEATURES` + past-only rolling stats/deltas) | Guarantees `capacity_ah`, `soh_pct`, `rul_cycles`, `dis_duration_s`, and `discharge_cycle` never leak into predictors. |
| **2. Missing Value Treatment** | `SimpleImputer(strategy="median")` inside `ColumnTransformer` | Median imputation is robust to skewed distributions and ensures zero crashes if future CSV uploads have missing sensor values. |
| **3. Categorical Encoding** | `battery_id` excluded from predictors; targets encoded as `0=Healthy`, `1=Moderate`, `2=Critical` | Prevents the model from memorizing cell IDs instead of learning physical degradation behavior. |
| **4. Feature Scaling** | `StandardScaler` applied **only** to `Linear Regression` and `Logistic Regression` | Linear/logistic coefficients require comparable feature scales; Decision Trees and Random Forest are scale-invariant, so scaling is intentionally omitted (`build_tree_preprocessor`). |
| **5. Validation Splits** | Chronological Time-Based Split (`80/20` SOH & Risk; `60/40` RUL) + Leave-One-Battery-Out (LOGO) | Prevents future cycles from leaking into training and verifies generalization to unseen battery cells. |
| **6. Pipeline Consistency** | Same `ColumnTransformer` fitted on training split only & saved as `models/*_preprocessor.pkl` | Eliminates train-test leakage and guarantees identical transformations in the Streamlit dashboard. |
