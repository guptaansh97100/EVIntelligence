# Stage 3: Data Cleaning Report

**Script:** `src/data_cleaning.py`  
**Raw Data Preserved:** `data/raw/nasa_battery.zip` and `data/raw/extracted/5. Battery Data Set/` (unmodified)  
**Cleaned Outputs:** `data/processed/cleaned_all_operations.csv`, `cleaned_all_valid_discharges.csv`, `cleaned_benchmark_cycles.csv`, `sensor_timeseries.csv`

---

## 1. Before-and-After Cleaning Statistics

| Data Quality Metric | Raw Dataset (Before) | Cleaned Result (After) | Action Taken |
|---|---:|---:|---|
| Total operational records | 7,565 | 7,565 logged (`cleaned_all_operations.csv`) | Sorted chronologically per `battery_id`; raw preserved |
| Unique battery cells | 34 | 34 (`B0005`–`B0056`) | Verified identifiers from struct keys & filenames |
| Charge cycles | 2,815 | 2,778 valid / 37 aborted flagged | Short (`<60s`) or over-voltage (`>4.5V`) flagged `is_aborted_charge=True` |
| Charge cycles with non-finite sensor arrays | 25 | 0 non-finite points in computed stats | Filtered `np.isfinite()` sample indices before summarizing |
| Discharge cycles | 2,794 | **2,750** valid paired discharges | Excluded 25 missing + 19 zero-capacity crash records from target modeling |
| Missing/empty `Capacity` entries | 25 (`B0050`: 4, `B0052`: 21) | 0 missing in `cleaned_all_valid_discharges.csv` | Flagged `is_missing_capacity=True`; **never** imputed arbitrarily |
| Zero (`0.0 Ah`) `Capacity` entries | 19 (4°C crashed runs) | 0 invalid in `cleaned_all_valid_discharges.csv` | Flagged `is_zero_capacity=True`; excluded from capacity targets |
| Duplicate operations / paired cycles | 0 / 0 | 0 / 0 | Verified by `(battery_id, operation_type, timestamp)` |
| Benchmark 2.00 Ah 24°C cohort (`B0005`, `B0006`, `B0007`, `B0018`) | 636 discharge cycles | **636** clean paired cycles | `0` missing charge links; `0` IQR capacity/temp outliers |

---

## 2. Cleaning Rules Followed

1. **Raw Data Preservation:** No `.mat` file was altered; all cleaned datasets are stored separately in `data/processed/`.
2. **No Arbitrary Target Filling:** The `25` missing `Capacity` cycles (`B0050`, `B0052`) and `19` zero-capacity crash cycles were flagged and excluded from capacity-target training rather than replaced with `0` or interpolated guesses.
3. **Datetime Conversion & Chronological Sorting:** All MATLAB `[Y, M, D, h, m, s]` arrays were converted to ISO `datetime` and sorted chronologically per battery before sequential cycle indexing.
4. **Outlier Investigation:** IQR checks on `cleaned_benchmark_cycles.csv` confirmed `0` capacity IQR outliers and `0` peak discharge temperature IQR outliers; natural aging fade (`2.035 Ah` → `1.154 Ah`) and thermal rise (`24°C` → `41.4°C`) were retained as genuine physical degradation behavior.
