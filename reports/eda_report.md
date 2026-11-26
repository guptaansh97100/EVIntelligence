# Stage 5: Exploratory Data Analysis (EDA) Report

**Script:** `src/eda.py`  
**Figures Directory:** `reports/figures/` (12 plots saved)

---

## 1. Descriptive Statistics (`B0005`, `B0006`, `B0007`, `B0018`, N = 636 cycles)

| Variable | Mean | Median | Mode | Min | Max | Std Dev | Variance | Q25 / Q75 | 95th Pct |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| **Capacity (Ah)** | 1.5817 | 1.5597 | 1.1538 | 1.1538 | 2.0353 | 0.1988 | 0.0395 | 1.4211 / 1.7635 | 1.8807 |
| **SOH (%)** | 79.08 | 77.98 | 57.69 | 57.69 | 101.77 | 9.94 | 98.77 | 71.06 / 88.17 | 94.03 |
| **Mean Discharge Voltage (V)** | 3.4986 | 3.5025 | 3.4039 | 3.4039 | 3.5736 | 0.0475 | 0.0023 | 3.4667 / 3.5411 | 3.5649 |
| **Mean Discharge Current (A)** | -1.8341 | -1.8510 | -1.9998 | -1.9998 | -1.5170 | 0.1027 | 0.0106 | -1.9126 / -1.7730 | -1.6615 |
| **Mean Discharge Temp (°C)** | 32.33 | 32.37 | 30.10 | 30.10 | 34.49 | 0.97 | 0.94 | 31.52 / 33.18 | 33.81 |
| **Peak Discharge Temp (°C)** | 39.57 | 39.67 | 36.37 | 36.37 | 42.33 | 1.44 | 2.07 | 38.37 / 40.87 | 41.44 |
| **Total Charge Duration (s)** | 10,433.7 | 10,516.0 | 10,804.8 | 1,855.7 | 10,815.4 | 558.3 | 311,664.5 | 10,212.2 / 10,790.0 | 10,806.8 |
| **CC Charge Duration (s)** | 2,316.3 | 2,293.1 | 1,660.5 | 6.9 | 3,535.1 | 660.7 | 436,495.3 | 1,856.5 / 2,889.6 | 3,267.9 |
| **CV Charge Duration (s)** | 8,117.4 | 8,205.5 | 6,770.8 | 1,848.5 | 9,775.4 | 804.5 | 647,276.2 | 7,587.2 / 8,668.4 | 9,363.6 |

---

## 2. Key EDA Observations & Visual Evidence

1. **Capacity & SOH Distributions (`01_capacity_distribution.png`, `07_soh_distribution.png`):** Capacity spans `1.1538–2.0353 Ah` (`57.69%–101.77%` SOH). Of the 636 cycles, **283** are Healthy (`>=80%`), **222** Moderate (`70–80%`), and **131** Critical (`<70%` / `<=1.40 Ah`).
2. **Capacity Fade Trajectories (`05_capacity_vs_discharge_cycle.png`, `06_battery_wise_capacity_degradation.png`):** All cells exhibit steady capacity decay punctuated by brief **capacity recovery bumps** following impedance/rest pauses (notably causing `B0006` and `B0018` to cross `1.40 Ah` temporarily before permanent EOL).
3. **Voltage & Thermal Aging Signatures (`02_voltage_distribution.png`, `04_temperature_distribution.png`):** As batteries age, mean discharge voltage drops (`r = +0.8963` with SOH), 60-second initial voltage sag deepens (`r = -0.8810`), and peak temperature rise intensifies (`r = -0.6675`).
4. **Charging Behaviour Shift (`08_charging_behaviour.png`, `09_cc_duration_vs_capacity.png`, `10_cv_duration_vs_capacity.png`):** Total charge time remains near `~10,500 s`, but **CC duration drops sharply with aging (`r = +0.8916`)** while **CV top-off duration expands (`r = -0.8348`)** because higher internal resistance drives terminal voltage to `4.2 V` prematurely.
5. **Fleet Coverage (`12_battery_wise_cycle_distribution.png`):** Visualizes all `7,565` charge, discharge, and impedance operations across all 34 NASA cells.
