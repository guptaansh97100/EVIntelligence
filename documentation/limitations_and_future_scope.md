# Limitations and Future Scope

## 1. Current Project Limitations

1. **Laboratory Testbed Environment:** The NASA PCoE dataset was recorded under controlled chamber temperatures (`24°C` for the benchmark cohort) and fixed `1.5 A` CC-CV / `2 A` CC load profiles rather than dynamic real-world EV driving cycles.
2. **Unavailable ODF Vehicle Attributes:** `Vehicle ID`, `Driving Distance`, and `Fast-Charging Frequency` are absent from the NASA dataset and were intentionally not fabricated.
3. **Relative SOC Proxy Only:** True BMS State of Charge (`SOC`) is not logged; only within-cycle coulomb-counted relative discharge `SOC` (`0–100%`) can be derived.
4. **Small Number of Complete Run-to-Failure Cells:** Across all 34 NASA cells, only 3 cells (`B0005`, `B0006`, `B0018`) strictly cross the `1.40 Ah` EOL threshold cleanly under uniform 24°C 2A testing (`B0007` reaches `1.4005 Ah` and is right-censored). This limits cross-battery generalization for RUL.
5. **Derived Health-State Classification:** `Healthy`, `Moderate`, and `Critical` classes are derived directly from SOH capacity thresholds (`>=80%`, `70–80%`, `<70%`), not actual catastrophic thermal-runaway or short-circuit failure events.
6. **Tree Extrapolation Constraint:** Decision Tree and Random Forest Regressors cannot extrapolate below the minimum SOH or RUL seen in chronological training data, making Linear Regression stronger for continuous future extrapolation in this small-cohort setting.

## 2. Future Scope

1. **Real-World EV Fleet Telemetry Integration:** Incorporate CAN-bus/BMS logs containing dynamic drive-cycle currents, ambient weather swings, odometer distance, and DC fast-charging events.
2. **Expanded Battery Chemistries:** Validate models on multi-chemistry aging datasets (e.g., LFP, NMC, NCA) and larger cell counts to strengthen cross-cell RUL generalization.
3. **Closed-Loop Charging Optimization:** Extend the recommendation engine into adaptive charge-current/cutoff scheduling to slow capacity fade under high thermal stress.
4. **Live BMS Edge / Cloud Deployment:** Connect trained preprocessing + inference pipelines to streaming telemetry APIs for continuous fleet inspection alerts.
