# Stage 8: Machine Learning Model Training Report

**Scripts:** `src/soh_model.py`, `src/rul_model.py`, `src/classification_model.py`  
**Saved Artifacts (`models/`):** `soh_model.pkl`, `soh_preprocessor.pkl`, `rul_model.pkl`, `rul_preprocessor.pkl`, `classification_model.pkl`, `classification_preprocessor.pkl`, `model_metrics.json`

---

## 1. Models Trained & Configurations

### A. SOH Regression (N = 636 cycles across `B0005`, `B0006`, `B0007`, `B0018`)
1. **Linear Regression:** `SimpleImputer(median) + StandardScaler() + LinearRegression()`
2. **Decision Tree Regressor:** `SimpleImputer(median) + DecisionTreeRegressor(max_depth=6, min_samples_leaf=4, random_state=42)` (no scaling)
3. **Random Forest Regressor:** `SimpleImputer(median) + RandomForestRegressor(n_estimators=200, max_depth=8, min_samples_leaf=3, random_state=42)` (no scaling)

### B. RUL Regression (N = 468 cycles across verified EOL cells `B0005`, `B0006`, `B0018`)
Same 3 regression architectures trained strictly on validated `1.40 Ah` EOL trajectories. `B0007` (`min=1.4005 Ah`) is excluded from ground-truth RUL training.

### C. Battery Health-State Classification (N = 636 cycles; `Healthy=283`, `Moderate=222`, `Critical=131`)
1. **Logistic Regression:** `SimpleImputer(median) + StandardScaler() + LogisticRegression(max_iter=2000, random_state=42)`
2. **Decision Tree Classifier:** `SimpleImputer(median) + DecisionTreeClassifier(max_depth=5, min_samples_leaf=4, random_state=42)`
3. **Random Forest Classifier:** `SimpleImputer(median) + RandomForestClassifier(n_estimators=200, max_depth=8, min_samples_leaf=3, random_state=42)`

## 2. Anti-Leakage & Validation Protocol
- **40 Strictly Leak-Free Input Features:** Charging CC/CV durations, CC ratio, mean/min/max/slope discharge voltage, 60s voltage drop, thermal rise/slopes, and 5-cycle past-only rolling statistics.
- **Validation 1 (Time-Based Future Split):** Chronological split (`first 80% → last 20%` for SOH/Risk; `first 60% → last 40%` for RUL).
- **Validation 2 (Leave-One-Battery-Out / LOGO):** Trains on `N-1` cells and evaluates full degradation history on the unseen held-out cell.
