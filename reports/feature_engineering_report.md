# Stage 6: Feature Engineering Report

**Script:** `src/feature_engineering.py`  
**Output Dataset:** `data/processed/battery_features_engineered.csv` (`636` rows × `57` columns, `40` leak-free ML features, `0` missing values)

## 1. Leak-Free ML Input Features (40 Features)

### A. Discharge Sensor Features (13 features)
- `dis_voltage_mean`, `dis_voltage_std`, `dis_voltage_min`, `dis_voltage_max`: Terminal voltage statistics under 2A load.
- `dis_voltage_drop_60s`: `V(0) - V(60s)` — captures instantaneous ohmic/internal resistance voltage sag.
- `dis_voltage_slope_300s`: Linear voltage decay slope (`V/s`) in the first 300s of discharge.
- `dis_current_mean`, `dis_current_std`: Measured load current stability.
- `dis_temp_mean`, `dis_temp_std`, `dis_temp_max`, `dis_temp_rise` (`T_max - T_start`), `dis_temp_slope_300s`: Thermal rise & self-heating rate.

### B. Preceding Charge-Cycle Features (9 features)
- `chg_duration_s`: Total preceding charge duration (s).
- `chg_cc_duration_s`: Time spent in Constant Current (CC) stage before reaching `4.19 V`.
- `chg_cv_duration_s`: Time spent in Constant Voltage (CV) top-off stage (`>= 4.19 V`).
- `chg_cc_ratio`: `chg_cc_duration_s / chg_duration_s` — physically shrinks as internal resistance rises.
- `chg_voltage_mean`, `chg_current_mean`, `chg_temp_mean`, `chg_temp_max`, `chg_temp_rise`: Charging electrical/thermal profile.

### C. Past-Only Rolling Statistics & Lag Deltas (18 features, window = 5 cycles)
Computed per `battery_id` after chronological sorting (`roll5_mean`, `roll5_std`, `delta5` using `shift(4)`):
- Applied strictly to: `chg_cc_ratio`, `chg_cv_duration_s`, `dis_voltage_mean`, `dis_voltage_drop_60s`, `dis_temp_max`, `dis_temp_slope_300s`.

## 2. Analytics-Only Engineered Columns (Excluded from ML Inputs)
- `prev_cycle_capacity_ah`: Lag-1 capacity (`shift(1)` per battery).
- `capacity_change_ah`: Cycle-to-cycle capacity delta.
- `rolling_avg_capacity_ah`: 5-cycle rolling mean capacity.
- `rolling_temp_avg_c`: 5-cycle rolling mean temperature.
- `capacity_fade_per_cycle`: Rolling 5-cycle average capacity fade rate (`Ah/cycle`).
