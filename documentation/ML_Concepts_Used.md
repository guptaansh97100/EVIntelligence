# Machine Learning Concepts Used in EV Battery Health Prediction

This document explains every Python, Data Science, Machine Learning, Ensemble, and Time-Series concept actually implemented in this project.

---

## 1. Python & Data Science Foundations

### 1.1 Variables, Data Types, Lists, Dictionaries, Functions, Loops & Conditionals
- **Meaning:** Core Python structures for storing scalar measurements (`float`, `int`, `str`), ordered collections (`list`), key-value mappings (`dict`), reusable logic (`def`), iteration (`for`), and branching (`if/elif/else`).
- **Why Required:** Parsing MATLAB `.mat` battery structs requires iterating over 34 files and 7,565 cycle dictionaries cleanly.
- **Dataset Example:** Classifying `soh_pct = 78.5%` using `if soh_pct >= 80: "Healthy" elif soh_pct >= 70: "Moderate" else: "Critical"` returns `"Moderate"`.
- **Implementation File:** `src/data_cleaning.py`, `src/target_creation.py`.

### 1.2 Pandas, NumPy, Matplotlib & Seaborn
- **Meaning:** `NumPy` provides vectorized numerical arrays; `Pandas` provides tabular `DataFrame` operations (`groupby`, `rolling`, `merge`); `Matplotlib` and `Seaborn` render publication-grade charts.
- **Where Used:** Array cleaning (`np.isfinite`), coulomb counting (`np.cumsum`), rolling windows (`df.groupby("battery_id").rolling(5)`), and 18 saved charts in `reports/figures/`.

---

## 2. Exploratory Data Analysis (EDA) Concepts

- **Mean, Median, Mode:** Central tendency of capacity (`mean = 1.5817 Ah`, `median = 1.5597 Ah`).
- **Min, Max, Standard Deviation & Variance:** Spread of aging (`capacity_ah`: `1.1538–2.0353 Ah`, `std = 0.1988 Ah`, `var = 0.0395`).
- **Quartiles (`Q25, Q50, Q75`) & 95th Percentile:** `soh_pct` quartiles (`71.06%`, `77.98%`, `88.17%`) and `p95 = 94.03%`.
- **Histograms, Box Plots, Scatter Plots & Correlation Heatmap:** Visualize distributions, thermal differences, CC/CV shifts, and Pearson correlation (`dis_voltage_mean` vs `soh_pct`: `r = +0.8963`; `dis_voltage_drop_60s` vs `soh_pct`: `r = -0.8810`).
- **Outlier Investigation:** Interquartile Range (`IQR = Q3 - Q1`) check confirmed `0` capacity/temperature outliers inside the 4-cell benchmark cohort (`src/data_cleaning.py`).

---

## 3. Data Preprocessing & Leakage Prevention

- **Missing Value Detection & Handling:** Flagged `25` empty `Capacity` records (`B0050`, `B0052`) and `19` zero-capacity crash runs without fabricating labels; used `SimpleImputer(strategy="median")` inside `ColumnTransformer` (`src/preprocessing.py`).
- **Duplicate Detection & Datetime Conversion:** Verified `0` duplicates across `7,565` operations; converted `[Y, M, D, h, m, s]` into ISO `datetime` for chronological sorting.
- **Feature Selection & Leakage Prevention:** Explicitly excluded `capacity_ah`, `soh_pct`, `rul_cycles`, `dis_duration_s`, and `discharge_cycle` from `X` (`FORBIDDEN_LEAKAGE_COLS` assertion in `src/preprocessing.py`).
- **Feature Scaling (`StandardScaler`):** Fitted **only on training data** inside `Pipeline` for `Linear Regression` and `Logistic Regression`; intentionally **omitted** for scale-invariant `Decision Tree` and `Random Forest` (`build_tree_preprocessor`).

---

## 4. Feature Engineering & Time-Series Analytics

- **Battery-Wise Chronological Grouping (`groupby("battery_id")`) & Lag/Rolling Statistics:** Computed 5-cycle past-only rolling means (`roll5_mean`), rolling std (`roll5_std`), and lag-4 deltas (`delta5`) on charging/sensor telemetry (`chg_cc_ratio`, `chg_cv_duration_s`, `dis_voltage_mean`, `dis_voltage_drop_60s`, `dis_temp_max`, `dis_temp_slope_300s`).
- **Temporal Validation & Leave-One-Battery-Out (LOGO):** Chronological `80/20` (`SOH/Risk`) and `60/40` (`RUL`) splits prevent future cycles from leaking into past predictions; LOGO verifies generalization to unseen battery cells.
- **Note on Time-Series Scope:** Focuses on cycle-indexed degradation trends, rolling features, and temporal splits without claiming deep-learning sequence architectures (e.g., LSTM).

---

## 5. Supervised Machine Learning Concepts

- **Supervised Learning:** Learning a mapping `f(X) -> y` from labeled examples (`X` = 40 sensor/charging features; `y` = `soh_pct`, `rul_cycles`, or `health_risk_code`).
- **Train vs Test & Generalization:** Training split teaches parameters; unseen test split (future cycles or unseen battery cell) measures real generalization.

### Regression Models (`src/soh_model.py`, `src/rul_model.py`)
1. **Linear Regression:** Fits `ŷ = β₀ + Σ βᵢxᵢ` by minimizing squared error. Excels at extrapolating continuous SOH (`LOGO R² = 0.9307`) and RUL (`LOGO R² = 0.8149`).
2. **Decision Tree Regressor:** Recursively splits feature space from root node through decision nodes down to leaf nodes. Captures non-linear rules but cannot extrapolate outside training target bounds (`Time-Split RUL R² < 0`).
3. **Random Forest Regressor:** Ensemble of 200 trees trained via bootstrap sampling and random feature selection, averaging predictions (`LOGO SOH R² = 0.7823`).

### Classification Models (`src/classification_model.py`)
1. **Logistic Regression:** Uses the sigmoid/softmax function on scaled features to output class probabilities (`Time-Split Acc = 87.60%`).
2. **Decision Tree Classifier:** Learns interpretable threshold rules using Gini impurity (`Time-Split Acc = 90.70%`).
3. **Random Forest Classifier:** Trains 200 trees on bootstrap samples with random feature subspaces and uses **Majority Voting** (`Time-Split Acc = 96.12%`, `LOGO Acc = 75.47%`).

---

## 6. Ensemble Learning & Bias-Variance Trade-Off

- **Wisdom of the Crowd / Bagging (Bootstrap Aggregating):** Combining many diverse Decision Trees reduces variance without inflating bias.
- **Homogeneous Ensembles & Random Subspaces:** All 200 base learners in `RandomForest` are Decision Trees trained in parallel on bootstrap samples (`n_samples` drawn with replacement) while evaluating a random subset of features at each split—decorrelating trees so averaging/majority voting stabilizes predictions (`LOGO Risk Acc` improves from `73.74%` single tree to `75.47%` Random Forest).

---

## 7. Model Evaluation Metrics (`src/evaluation.py`)

- **Regression:** `MAE` (average absolute error), `MSE` (squared penalty), `RMSE` (error in target units), `MAPE` (percentage error), and `R²` (explained variance).
- **Classification:** `Accuracy`, `Precision` (false-alarm control), `Recall` (catching degraded batteries), `F1-score` (harmonic mean), `Confusion Matrix`, and per-class `Classification Report`.
- **Overfitting vs Underfitting:** Comparing `train_r2` (`0.995`) vs `test_r2` (`0.415` for RF SOH on future split) highlights tree extrapolation limits compared to `Linear Regression` (`train_r2 = 0.996`, `test_r2 = 0.958`).
