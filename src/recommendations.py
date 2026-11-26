"""Data-grounded charging & maintenance recommendation engine (Section 10).

Generates actionable recommendations strictly from observed NASA telemetry
(SOH, predicted RUL, temperature rise, CC/CV charging durations, and voltage
drop under load) without inventing unsupported EV driving or fast-charge inputs.
"""

from __future__ import annotations

from typing import Any


def generate_recommendations(
    soh_pct: float,
    rul_cycles: float | None,
    health_state: str,
    dis_temp_max: float,
    dis_temp_rise: float,
    chg_cc_ratio: float,
    chg_cv_duration_s: float,
    dis_voltage_drop_60s: float,
) -> list[dict[str, str]]:
    """Return prioritized maintenance and charging recommendations."""
    recs: list[dict[str, str]] = []

    if health_state == "High Risk (Inspection Required)" or soh_pct <= 70.0:
        recs.append(
            {
                "priority": "CRITICAL",
                "category": "Battery Inspection & Replacement Planning",
                "recommendation": (
                    f"SOH ({soh_pct:.1f}%) has reached or fallen below the 70% (1.40 Ah) EOL threshold. "
                    "Schedule physical cell inspection, capacity verification, and warranty/replacement planning."
                ),
            }
        )
    elif health_state == "Moderate" or soh_pct < 80.0:
        rul_msg = f" (~{rul_cycles:.0f} cycles estimated to 1.40 Ah EOL)" if rul_cycles is not None else ""
        recs.append(
            {
                "priority": "WARNING",
                "category": "Proactive Health Monitoring",
                "recommendation": (
                    f"Battery is in the Moderate degradation band (SOH {soh_pct:.1f}%{rul_msg}). "
                    "Avoid deep discharges below 2.7V cutoff and monitor capacity fade every 10 cycles."
                ),
            }
        )
    else:
        recs.append(
            {
                "priority": "NORMAL",
                "category": "Healthy Operating Band",
                "recommendation": (
                    f"Battery SOH ({soh_pct:.1f}%) is in the Healthy range (>=80%). "
                    "Continue standard CC-CV charging and periodic thermal monitoring."
                ),
            }
        )

    if dis_temp_max >= 40.0 or dis_temp_rise >= 15.0:
        recs.append(
            {
                "priority": "WARNING",
                "category": "Thermal Stress Mitigation",
                "recommendation": (
                    f"Peak discharge temperature reached {dis_temp_max:.1f}°C (rise +{dis_temp_rise:.1f}°C). "
                    "Allow post-discharge thermal cool-down before initiating charging and verify cooling airflow."
                ),
            }
        )

    if chg_cc_ratio < 0.35 or chg_cv_duration_s > 5000.0:
        recs.append(
            {
                "priority": "TIP",
                "category": "CC-CV Charging Optimization",
                "recommendation": (
                    f"Constant-Current (CC) phase dropped to {chg_cc_ratio*100:.1f}% of charge duration "
                    f"(CV phase {chg_cv_duration_s/60:.0f} min), indicating elevated internal resistance. "
                    "Prefer moderate charge rates and avoid prolonged high-voltage CV float hold at 4.2V."
                ),
            }
        )

    if dis_voltage_drop_60s >= 0.45:
        recs.append(
            {
                "priority": "TIP",
                "category": "Load & Internal Resistance",
                "recommendation": (
                    f"Early 60s voltage sag is elevated ({dis_voltage_drop_60s:.3f} V). "
                    "Reduce sustained high-current load bursts to limit ohmic heating and voltage collapse."
                ),
            }
        )

    return recs
