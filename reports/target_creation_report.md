# Stage 7: Target Variable Creation Report

**Script:** `src/target_creation.py`  
**Output Dataset:** `data/processed/battery_modeling_dataset.csv` (`636` rows × `68` columns)

## 1. State of Health (SOH)
- **Formula:** `SOH = (Current Capacity / 2.00 Ah) × 100` (verified 18650 nominal rated capacity = `2.00 Ah` from NASA README).
- **Unclipped Range:** `57.69%` to `101.77%` (`B0006` starts at `2.0353 Ah`, preserved unclipped as required).

## 2. Remaining Useful Life (RUL)
- **EOL Threshold:** `1.40 Ah` (`70%` of `2.00 Ah` nominal capacity).
- **Crossing Verification (First vs Permanent EOL):**

| Battery ID | Total Discharge Cycles | Initial Capacity (Ah) | Min Capacity (Ah) | First EOL Crossing (<=1.40 Ah) | Permanent EOL Crossing |
|---|---:|---:|---:|---:|---:|
| `B0005` | 168 | 1.8565 | 1.2875 | Cycle **125** | Cycle **125** |
| `B0006` | 168 | 2.0353 | 1.1538 | Cycle **109** | Cycle **122** |
| `B0018` | 132 | 1.8550 | 1.3411 | Cycle **97** | Cycle **123** |
| `B0007` | 168 | 1.8911 | 1.4005 | Not Reached (`NaN`) | Not Reached (`NaN`) |

- **Limitation:** Only 3 complete run-to-failure histories (`468` labeled cycles) cross `1.40 Ah`. `B0007` reaches `1.4005 Ah` and is kept unlabeled for RUL training/evaluation.

## 3. Health-State Classification Targets
Derived strictly from SOH thresholds (representing capacity-based health state, not catastrophic failure probability):
- **Healthy (`0`):** `SOH >= 80%` (`>= 1.60 Ah`) — **283 cycles**
- **Moderate (`1`):** `70% <= SOH < 80%` (`1.40 Ah <= C < 1.60 Ah`) — **222 cycles**
- **Critical (`2`):** `SOH < 70%` (`< 1.40 Ah`) — **131 cycles**
