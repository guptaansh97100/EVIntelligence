"""Parse official NASA PCoE Li-ion Battery Aging (.mat) files into clean CSVs.

Extracts cycle-level discharge/charge telemetry and downsampled time-series
sensor readings for B0005, B0006, B0007, and B0018 without inventing missing
attributes or fabricating EOL labels.
"""

from __future__ import annotations

import datetime as dt
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import scipy.io

BATTERY_IDS = ["B0005", "B0006", "B0007", "B0018"]
RATED_NOMINAL_CAPACITY_AH = 2.0
EOL_CAPACITY_AH = 1.40
HEALTHY_CAPACITY_AH = 1.60


def _parse_nasa_timestamp(time_vec: Any) -> str:
    """Convert NASA MATLAB [Y, M, D, h, m, s] array into ISO timestamp string."""
    arr = np.asarray(time_vec, dtype=float).ravel()
    year, month, day, hour, minute = [int(x) for x in arr[:5]]
    sec_float = float(arr[5])
    sec = int(sec_float)
    microsec = int(round((sec_float - sec) * 1_000_000))
    if microsec >= 1_000_000:
        microsec -= 1_000_000
        sec += 1
    base = dt.datetime(year, month, day, hour, minute, 0) + dt.timedelta(
        seconds=sec, microseconds=microsec
    )
    return base.isoformat()


def _safe_slope(t: np.ndarray, y: np.ndarray, max_time_s: float) -> float:
    """Compute linear slope dy/dt over [0, max_time_s] if enough valid points exist."""
    mask = np.isfinite(t) & np.isfinite(y) & (t <= max_time_s)
    if np.sum(mask) < 3:
        mask = np.isfinite(t) & np.isfinite(y)
        if np.sum(mask) < 3:
            return float("nan")
        t_sub = t[mask][: min(10, int(np.sum(mask)))]
        y_sub = y[mask][: min(10, int(np.sum(mask)))]
    else:
        t_sub = t[mask]
        y_sub = y[mask]
    if np.ptp(t_sub) <= 1e-6:
        return 0.0
    slope, _ = np.polyfit(t_sub, y_sub, 1)
    return float(slope)


def _extract_charge_metrics(charge_cycle: dict[str, Any] | None) -> dict[str, float]:
    """Extract clean charging-pattern metrics from a valid preceding charge cycle."""
    nan_result = {
        "chg_duration_s": np.nan,
        "chg_cc_duration_s": np.nan,
        "chg_cv_duration_s": np.nan,
        "chg_cc_ratio": np.nan,
        "chg_voltage_mean": np.nan,
        "chg_current_mean": np.nan,
        "chg_temp_mean": np.nan,
        "chg_temp_max": np.nan,
        "chg_temp_rise": np.nan,
    }
    if charge_cycle is None:
        return nan_result

    data = charge_cycle["data"]
    t = np.asarray(data["Time"], dtype=float).ravel()
    v = np.asarray(data["Voltage_measured"], dtype=float).ravel()
    i = np.asarray(data["Current_measured"], dtype=float).ravel()
    temp = np.asarray(data["Temperature_measured"], dtype=float).ravel()

    valid = np.isfinite(t) & np.isfinite(v) & np.isfinite(i) & np.isfinite(temp)
    if np.sum(valid) < 20 or float(t[valid][-1]) < 60.0 or float(np.nanmax(v[valid])) > 4.5:
        return nan_result

    t, v, i, temp = t[valid], v[valid], i[valid], temp[valid]
    duration = float(t[-1] - t[0])
    if duration <= 0:
        return nan_result

    # CC phase ends when cell voltage first reaches ~4.19V (CC-CV transition)
    cv_indices = np.where(v >= 4.19)[0]
    if len(cv_indices) > 0:
        t_cc_end = float(t[cv_indices[0]])
        cc_dur = max(0.0, t_cc_end - float(t[0]))
        cv_dur = max(0.0, float(t[-1]) - t_cc_end)
    else:
        cc_dur = duration
        cv_dur = 0.0

    return {
        "chg_duration_s": duration,
        "chg_cc_duration_s": cc_dur,
        "chg_cv_duration_s": cv_dur,
        "chg_cc_ratio": cc_dur / duration if duration > 0 else np.nan,
        "chg_voltage_mean": float(np.mean(v)),
        "chg_current_mean": float(np.mean(i)),
        "chg_temp_mean": float(np.mean(temp)),
        "chg_temp_max": float(np.max(temp)),
        "chg_temp_rise": float(np.max(temp) - temp[0]),
    }


def _health_state_label(capacity_ah: float) -> tuple[str, int]:
    """Derive battery health-state label from validated capacity thresholds."""
    if capacity_ah >= HEALTHY_CAPACITY_AH:
        return "Healthy", 0
    if capacity_ah > EOL_CAPACITY_AH:
        return "Moderate", 1
    return "High Risk (Inspection Required)", 2


def parse_all_batteries(
    raw_dir: Path = Path("data/raw/extracted/5. Battery Data Set"),
    out_dir: Path = Path("data/processed"),
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Parse NASA .mat files and save cycle-level and time-series CSV datasets."""
    out_dir.mkdir(parents=True, exist_ok=True)
    cycle_rows: list[dict[str, Any]] = []
    ts_rows: list[dict[str, Any]] = []

    for battery_id in BATTERY_IDS:
        mat_path = raw_dir / f"{battery_id}.mat"
        if not mat_path.exists():
            raise FileNotFoundError(f"Missing NASA dataset file: {mat_path}")

        mat = scipy.io.loadmat(str(mat_path), simplify_cells=True)
        cycles = mat[battery_id]["cycle"]

        last_valid_charge: dict[str, Any] | None = None
        dis_idx = 0
        battery_rows: list[dict[str, Any]] = []

        for raw_cycle_idx, cycle in enumerate(cycles, start=1):
            ctype = str(cycle["type"]).strip().lower()
            if ctype == "charge":
                d_chg = cycle["data"]
                t_c = np.asarray(d_chg["Time"], dtype=float).ravel()
                v_c = np.asarray(d_chg["Voltage_measured"], dtype=float).ravel()
                if len(t_c) >= 20 and float(t_c[-1]) >= 60.0 and float(np.nanmax(v_c)) <= 4.5:
                    last_valid_charge = cycle
                continue

            if ctype != "discharge":
                continue

            data = cycle["data"]
            cap = float(data["Capacity"])
            if not np.isfinite(cap) or cap <= 0:
                continue

            dis_idx += 1
            t = np.asarray(data["Time"], dtype=float).ravel()
            v = np.asarray(data["Voltage_measured"], dtype=float).ravel()
            i = np.asarray(data["Current_measured"], dtype=float).ravel()
            temp = np.asarray(data["Temperature_measured"], dtype=float).ravel()
            valid = np.isfinite(t) & np.isfinite(v) & np.isfinite(i) & np.isfinite(temp)
            t, v, i, temp = t[valid], v[valid], i[valid], temp[valid]

            timestamp = _parse_nasa_timestamp(cycle["time"])
            ambient_temp = float(cycle["ambient_temperature"])
            dis_duration = float(t[-1] - t[0])

            # Early-window voltage drop (~60s) & slopes (~300s) for non-leaking SOH/RUL features
            idx_60 = int(np.argmin(np.abs(t - (t[0] + 60.0))))
            v_drop_60s = float(v[0] - v[idx_60])
            v_slope_300s = _safe_slope(t - t[0], v, 300.0)
            t_slope_300s = _safe_slope(t - t[0], temp, 300.0)

            chg_metrics = _extract_charge_metrics(last_valid_charge)
            health_label, health_code = _health_state_label(cap)

            row = {
                "battery_id": battery_id,
                "discharge_cycle": dis_idx,
                "raw_cycle_index": raw_cycle_idx,
                "timestamp": timestamp,
                "ambient_temp_c": ambient_temp,
                "capacity_ah": cap,
                "nominal_capacity_ah": RATED_NOMINAL_CAPACITY_AH,
                "soh_pct": (cap / RATED_NOMINAL_CAPACITY_AH) * 100.0,
                "health_state": health_label,
                "health_risk_code": health_code,
                "dis_duration_s": dis_duration,
                "dis_voltage_mean": float(np.mean(v)),
                "dis_voltage_std": float(np.std(v)),
                "dis_voltage_min": float(np.min(v)),
                "dis_voltage_max": float(np.max(v)),
                "dis_voltage_drop_60s": v_drop_60s,
                "dis_voltage_slope_300s": v_slope_300s,
                "dis_current_mean": float(np.mean(i)),
                "dis_current_std": float(np.std(i)),
                "dis_temp_mean": float(np.mean(temp)),
                "dis_temp_std": float(np.std(temp)),
                "dis_temp_min": float(np.min(temp)),
                "dis_temp_max": float(np.max(temp)),
                "dis_temp_rise": float(np.max(temp) - temp[0]),
                "dis_temp_slope_300s": t_slope_300s,
                **chg_metrics,
            }
            battery_rows.append(row)

            # Downsampled time-series sensor readings + coulomb-counted relative SOC
            dt_sec = np.diff(t, prepend=t[0])
            ah_cum = np.cumsum(np.abs(i) * dt_sec) / 3600.0
            total_ah = float(ah_cum[-1]) if ah_cum[-1] > 0 else cap
            rel_soc = np.clip(100.0 * (1.0 - ah_cum / total_ah), 0.0, 100.0)

            sample_idx = np.unique(np.linspace(0, len(t) - 1, min(35, len(t)), dtype=int))
            for k in sample_idx:
                ts_rows.append(
                    {
                        "battery_id": battery_id,
                        "discharge_cycle": dis_idx,
                        "timestamp": timestamp,
                        "elapsed_time_s": float(t[k]),
                        "voltage_v": float(v[k]),
                        "current_a": float(i[k]),
                        "temperature_c": float(temp[k]),
                        "relative_soc_pct": float(rel_soc[k]),
                        "capacity_ah": cap,
                        "soh_pct": (cap / RATED_NOMINAL_CAPACITY_AH) * 100.0,
                    }
                )

        # Compute battery-level initial capacity, SOH vs cycle-1, and validated 1.40 Ah EOL RUL
        c0 = battery_rows[0]["capacity_ah"]
        eol_cycles = [
            r["discharge_cycle"] for r in battery_rows if r["capacity_ah"] <= EOL_CAPACITY_AH
        ]
        eol_cycle = eol_cycles[0] if eol_cycles else np.nan

        for r in battery_rows:
            r["initial_capacity_ah"] = c0
            r["soh_vs_initial_pct"] = (r["capacity_ah"] / c0) * 100.0
            r["eol_cycle"] = eol_cycle
            r["rul_cycles"] = (
                max(0.0, float(eol_cycle - r["discharge_cycle"]))
                if np.isfinite(eol_cycle)
                else np.nan
            )
            cycle_rows.append(r)

    cycles_df = pd.DataFrame(cycle_rows)
    ts_df = pd.DataFrame(ts_rows)

    cycles_df.to_csv(out_dir / "battery_cycles.csv", index=False)
    ts_df.to_csv(out_dir / "sensor_timeseries.csv", index=False)
    return cycles_df, ts_df


if __name__ == "__main__":
    c_df, t_df = parse_all_batteries()
    print(f"Saved battery_cycles.csv: {c_df.shape}")
    print(f"Saved sensor_timeseries.csv: {t_df.shape}")
    print(
        c_df.groupby("battery_id").agg(
            cycles=("discharge_cycle", "count"),
            c_start=("capacity_ah", "first"),
            c_min=("capacity_ah", "min"),
            eol_cycle=("eol_cycle", "first"),
            missing_chg=("chg_duration_s", lambda s: int(s.isna().sum())),
        )
    )
