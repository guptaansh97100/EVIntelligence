# Stage 9: Model Evaluation & Comparison Report

**Evaluation Script:** `src/evaluation.py`  
**Charts Saved (`reports/figures/`):** `13_actual_vs_predicted_soh.png` through `18_classification_model_comparison.png`

---

## 1. SOH Regression Results

| Model | Time-Based 80/20 (MAE / MSE / RMSE / MAPE / R²) | LOGO Unseen Cell (MAE / MSE / RMSE / MAPE / R²) |
|---|---|---|
| **Linear Regression (Selected)** | **0.6982% / 0.7218 / 0.8496% / 1.055% / 0.9582** | **2.1325% / 6.8386 / 2.6151% / 2.683% / 0.9307** |
| **Decision Tree Regressor** | 2.8275% / 11.9074 / 3.4507% / 4.375% / 0.3104 | 4.0443% / 25.2222 / 5.0222% / 5.219% / 0.7442 |
| **Random Forest Regressor** | 2.5521% / 10.1042 / 3.1787% / 3.963% / 0.4148 | 3.8365% / 21.4678 / 4.6333% / 4.986% / 0.7823 |

**Why Linear Regression wins for SOH:** Tree-based models (`DecisionTree`, `RandomForest`) cannot extrapolate below the lowest SOH seen in chronological training splits (`train_r2 = 0.995` vs `test_r2 = 0.415`), whereas `Linear Regression` extrapolates linearly with physical aging trends (`test_r2 = 0.958` chronological, `0.931` LOGO).

---

## 2. RUL Regression Results (`B0005`, `B0006`, `B0018`)

| Model | Time-Based 60/40 (MAE / MSE / RMSE / R²) | LOGO Unseen Cell (MAE / MSE / RMSE / MAPE(RUL>0) / R²) |
|---|---|---|
| **Linear Regression (Selected)** | **2.9602 / 21.5307 / 4.6401 / 0.2764** | **12.2826 / 258.4719 / 16.0771 / 59.353% / 0.8149** |
| **Decision Tree Regressor** | 20.2290 / 462.1989 / 21.4988 / -14.5332 | 17.1866 / 508.3288 / 22.5461 / 101.690% / 0.6360 |
| **Random Forest Regressor** | 18.4263 / 358.3326 / 18.9297 / -11.0425 | 15.5803 / 401.5290 / 20.0382 / 92.472% / 0.7125 |

**Key Observation:** In a truncated chronological `60/40` split, training rows have `RUL > 15` cycles, so Decision Trees and Random Forests cannot predict down toward `RUL = 0` (`R² < 0`). Under full-trajectory **LOGO**, `Linear Regression` achieves `R² = 0.8149` (`MAE = 12.28` cycles).

---

## 3. Health-State Classification Results (`Healthy` / `Moderate` / `Critical`)

| Model | Time-Based 80/20 (Acc / Macro P / Macro R / Macro F1) | LOGO Unseen Cell (Acc / Macro P / Macro R / Macro F1) |
|---|---|---|
| **Logistic Regression** | 0.8760 / 0.8621 / 0.9080 / 0.8694 | 0.6792 / 0.6451 / 0.6241 / 0.6262 |
| **Decision Tree Classifier** | 0.9070 / 0.8877 / 0.9249 / 0.8996 | 0.7374 / 0.7116 / 0.6903 / 0.6937 |
| **Random Forest Classifier (Selected)** | **0.9612 / 0.9468 / 0.9713 / 0.9571** | **0.7547 / 0.7102 / 0.6988 / 0.7019** |

**Why Random Forest Classifier wins:** Bagging 200 trees over random feature subsets reduces overfitting compared to a single Decision Tree (`LOGO Acc: 75.47% vs 73.74%`) and captures non-linear class boundaries better than Logistic Regression (`67.92%`).
