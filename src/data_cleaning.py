"""Stage 3: Data Cleaning for NASA PCoE Li-Ion Battery Aging Dataset (All 34 Cells).

Reads all 34 raw .mat files (7,565 operational records), logs raw data quality
issues (missing capacities, 0.0 Ah crash records, non-finite sensor arrays,
aborted charge cycles, duplicates, outliers), cleans and sorts records
chronologically per battery, and exports cleaned CSVs without altering raw files.
"""

from __future__ import annotations

import datetime as dt
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import scipy.io

RAW_DIR = Path("data/raw/extracted/5. Battery Data Set")
PROCESSED_DIR = Path("data/processed")
BENCHMARK_CELLS = ["B0005", "B0006", "B0007", "B0018"]


def parse_timestamp(time_vec: Any) -> dt.datetime:
    """Convert MATLAB [Y, M, D, h, m, s] array into Python datetime."""
    arr = np.asarray(time_vec, dtype=float).ravel()
    year, month, day, hour, minute = [int(x) for x in arr[:5]]
    sec_float = float(arr[5])
    sec = int(sec_float)
    microsec = int(round((sec_float - sec) * 1_000_000))
    if microsec >= 1_000_000:
        microsec -= 1_000_000
        sec += 1
    return dt.datetime(year, month, day, hour, minute, 0) + dt.timedelta(
        seconds=sec, microseconds=microsec
    )


def safe_slope(t: np.ndarray, y: np.ndarray, max_time_s: float) -> float:
    """Compute linear slope dy/dt over initial window [0, max_time_s]."""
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


def extract_charge_summary(data: Any) -> dict[str, Any]:
    """Clean sensor arrays inside a charge record and extract CC/CV metrics."""
    t = np.asarray(data["Time"], dtype=float).ravel()
    v = np.asarray(data["Voltage_measured"], dtype=float).ravel()
    i = np.asarray(data["Current_measured"], dtype=float).ravel()
    temp = np.asarray(data["Temperature_measured"], dtype=float).ravel()

    has_nonfinite = bool(
        np.any(~np.isfinite(t))
        or np.any(~np.isfinite(v))
        or np.any(~np.isfinite(i))
        or np.any(~np.isfinite(temp))
    )
    valid = np.isfinite(t) & np.isfinite(v) & np.isfinite(i) & np.isfinite(temp)
    if np.sum(valid) < 20:
        return {
            "has_nonfinite_sensor": has_nonfinite,
            "is_aborted_charge": True,
            "chg_duration_s": np.nan,
            "chg_cc_duration_s": np.nan,
            "chg_cv_duration_s": np.nan,
            "chg_cc_ratio": np.nan,
            "chg_voltage_mean": np.nan,
            "chg_voltage_max": np.nan,
            "chg_current_mean": np.nan,
            "chg_temp_mean": np.nan,
            "chg_temp_max": np.nan,
            "chg_temp_rise": np.nan,
            "n_samples": int(len(t)),
        }

    t, v, i, temp = t[valid], v[valid], i[valid], temp[valid]
    duration = float(t[-1] - t[0])
    v_max = float(np.max(v))
    is_aborted = bool(duration < 60.0 or v_max > 4.5)

    if is_aborted:
        return {
            "has_nonfinite_sensor": has_nonfinite,
            "is_aborted_charge": True,
            "chg_duration_s": duration,
            "chg_cc_duration_s": np.nan,
            "chg_cv_duration_s": np.nan,
            "chg_cc_ratio": np.nan,
            "chg_voltage_mean": float(np.mean(v)),
            "chg_voltage_max": v_max,
            "chg_current_mean": float(np.mean(i)),
            "chg_temp_mean": float(np.mean(temp)),
            "chg_temp_max": float(np.max(temp)),
            "chg_temp_rise": float(np.max(temp) - temp[0]),
            "n_samples": int(len(t)),
        }

    cv_idx = np.where(v >= 4.19)[0]
    if len(cv_idx) > 0:
        t_cc_end = float(t[cv_idx[0]])
        cc_dur = max(0.0, t_cc_end - float(t[0]))
        cv_dur = max(0.0, float(t[-1]) - t_cc_end)
    else:
        cc_dur = duration
        cv_dur = 0.0

    return {
        "has_nonfinite_sensor": has_nonfinite,
        "is_aborted_charge": False,
        "chg_duration_s": duration,
        "chg_cc_duration_s": cc_dur,
        "chg_cv_duration_s": cv_dur,
        "chg_cc_ratio": cc_dur / duration if duration > 0 else np.nan,
        "chg_voltage_mean": float(np.mean(v)),
        "chg_voltage_max": v_max,
        "chg_current_mean": float(np.mean(i)),
        "chg_temp_mean": float(np.mean(temp)),
        "chg_temp_max": float(np.max(temp)),
        "chg_temp_rise": float(np.max(temp) - temp[0]),
        "n_samples": int(len(t)),
    }


def extract_discharge_summary(data: Any) -> dict[str, Any]:
    """Clean sensor arrays inside a discharge record and validate capacity."""
    t = np.asarray(data["Time"], dtype=float).ravel()
    v = np.asarray(data["Voltage_measured"], dtype=float).ravel()
    i = np.asarray(data["Current_measured"], dtype=float).ravel()
    temp = np.asarray(data["Temperature_measured"], dtype=float).ravel()

    cap_arr = np.asarray(data["Capacity"], dtype=float).ravel() if "Capacity" in data.dtype.names else np.array([])
    cap = float(cap_arr[0]) if (cap_arr.size > 0 and np.isfinite(cap_arr[0])) else np.nan

    has_nonfinite = bool(
        np.any(~np.isfinite(t))
        or np.any(~np.isfinite(v))
        or np.any(~np.isfinite(i))
        or np.any(~np.isfinite(temp))
    )
    valid = np.isfinite(t) & np.isfinite(v) & np.isfinite(i) & np.isfinite(temp)
    t, v, i, temp = t[valid], v[valid], i[valid], temp[valid]

    if len(t) < 5:
        return {
            "has_nonfinite_sensor": has_nonfinite,
            "capacity_ah": cap,
            "is_missing_capacity": bool(np.isnan(cap)),
            "is_zero_capacity": bool(np.isfinite(cap) and cap <= 0.0),
            "dis_duration_s": np.nan,
            "dis_voltage_mean": np.nan,
            "dis_voltage_std": np.nan,
            "dis_voltage_min": np.nan,
            "dis_voltage_max": np.nan,
            "dis_voltage_drop_60s": np.nan,
            "dis_voltage_slope_300s": np.nan,
            "dis_current_mean": np.nan,
            "dis_current_std": np.nan,
            "dis_temp_mean": np.nan,
            "dis_temp_std": np.nan,
            "dis_temp_min": np.nan,
            "dis_temp_max": np.nan,
            "dis_temp_rise": np.nan,
            "dis_temp_slope_300s": np.nan,
            "n_samples": int(len(t)),
        }

    t_rel = t - t[0]
    idx_60 = int(np.argmin(np.abs(t_rel - 60.0)))
    return {
        "has_nonfinite_sensor": has_nonfinite,
        "capacity_ah": cap,
        "is_missing_capacity": bool(np.isnan(cap)),
        "is_zero_capacity": bool(np.isfinite(cap) and cap <= 0.0),
        "dis_duration_s": float(t[-1] - t[0]),
        "dis_voltage_mean": float(np.mean(v)),
        "dis_voltage_std": float(np.std(v)),
        "dis_voltage_min": float(np.min(v)),
        "dis_voltage_max": float(np.max(v)),
        "dis_voltage_drop_60s": float(v[0] - v[idx_60]),
        "dis_voltage_slope_300s": safe_slope(t_rel, v, 300.0),
        "dis_current_mean": float(np.mean(i)),
        "dis_current_std": float(np.std(i)),
        "dis_temp_mean": float(np.mean(temp)),
        "dis_temp_std": float(np.std(temp)),
        "dis_temp_min": float(np.min(temp)),
        "dis_temp_max": float(np.max(temp)),
        "dis_temp_rise": float(np.max(temp) - temp[0]),
        "dis_temp_slope_300s": safe_slope(t_rel, temp, 300.0),
        "n_samples": int(len(t)),
    }


def extract_impedance_summary(data: Any) -> dict[str, Any]:
    """Extract scalar Re and Rct values from impedance record if available."""
    re_arr = np.asarray(data["Re"]).ravel() if "Re" in data.dtype.names else np.array([])
    rct_arr = np.asarray(data["Rct"]).ravel() if "Rct" in data.dtype.names else np.array([])
    re_real = float(np.real(re_arr[0])) if re_arr.size > 0 else np.nan
    rct_real = float(np.real(rct_arr[0])) if rct_arr.size > 0 else np.nan
    re_val = re_real if np.isfinite(re_real) else np.nan
    rct_val = rct_real if np.isfinite(rct_real) else np.nan
    return {"re_ohm": re_val, "rct_ohm": rct_val}


def run_data_cleaning(
    raw_dir: Path = RAW_DIR,
    out_dir: Path = PROCESSED_DIR,
) -> dict[str, Any]:
    """Inspect, clean, sort, pair, and export NASA battery data across all 34 cells."""
    out_dir.mkdir(parents=True, exist_ok=True)
    mat_files = sorted(f for f in os.listdir(raw_dir) if f.endswith(".mat"))

    all_ops: list[dict[str, Any]] = []
    paired_cycles: list[dict[str, Any]] = []
    timeseries_rows: list[dict[str, Any]] = []

    for mf in mat_files:
        battery_id = mf[:-4]
        mat = scipy.io.loadmat(str(raw_dir / mf), simplify_cells=False)
        cycles = mat[battery_id][0, 0]["cycle"][0]

        raw_records: list[tuple[dt.datetime, int, str, float, Any]] = []
        for idx, cyc in enumerate(cycles, start=1):
            ctype = str(cyc["type"][0]).strip().lower()
            amb_temp = float(np.asarray(cyc["ambient_temperature"]).ravel()[0])
            ts = parse_timestamp(cyc["time"])
            data = cyc["data"][0, 0]
            raw_records.append((ts, idx, ctype, amb_temp, data))

        # Chronological sort per battery
        raw_records.sort(key=lambda x: (x[0], x[1]))

        chg_seq = 0
        dis_seq = 0
        imp_seq = 0
        last_valid_chg: dict[str, Any] | None = None
        last_valid_imp: dict[str, Any] = {"re_ohm": np.nan, "rct_ohm": np.nan}

        for op_seq, (ts, raw_idx, ctype, amb_temp, data) in enumerate(raw_records, start=1):
            base = {
                "battery_id": battery_id,
                "operation_seq": op_seq,
                "raw_cycle_index": raw_idx,
                "operation_type": ctype,
                "timestamp": ts.isoformat(),
                "ambient_temp_c": amb_temp,
                "is_benchmark_cell": battery_id in BENCHMARK_CELLS,
            }

            if ctype == "charge":
                chg_seq += 1
                summary = extract_charge_summary(data)
                all_ops.append({**base, "type_seq": chg_seq, **summary})
                if not summary["is_aborted_charge"]:
                    last_valid_chg = summary

            elif ctype == "impedance":
                imp_seq += 1
                imp_summary = extract_impedance_summary(data)
                all_ops.append({**base, "type_seq": imp_seq, **imp_summary})
                last_valid_imp = imp_summary

            elif ctype == "discharge":
                dis_seq += 1
                dis_summary = extract_discharge_summary(data)
                all_ops.append({**base, "type_seq": dis_seq, **dis_summary})

                is_valid_dis = (
                    not dis_summary["is_missing_capacity"]
                    and not dis_summary["is_zero_capacity"]
                    and np.isfinite(dis_summary["dis_duration_s"])
                    and dis_summary["dis_duration_s"] > 0
                )

                if is_valid_dis:
                    chg_info = last_valid_chg or {
                        "chg_duration_s": np.nan,
                        "chg_cc_duration_s": np.nan,
                        "chg_cv_duration_s": np.nan,
                        "chg_cc_ratio": np.nan,
                        "chg_voltage_mean": np.nan,
                        "chg_voltage_max": np.nan,
                        "chg_current_mean": np.nan,
                        "chg_temp_mean": np.nan,
                        "chg_temp_max": np.nan,
                        "chg_temp_rise": np.nan,
                    }
                    paired_cycles.append(
                        {
                            "battery_id": battery_id,
                            "discharge_cycle": dis_seq,
                            "operation_seq": op_seq,
                            "timestamp": ts.isoformat(),
                            "ambient_temp_c": amb_temp,
                            "is_benchmark_cell": battery_id in BENCHMARK_CELLS,
                            "capacity_ah": dis_summary["capacity_ah"],
                            "dis_duration_s": dis_summary["dis_duration_s"],
                            "dis_voltage_mean": dis_summary["dis_voltage_mean"],
                            "dis_voltage_std": dis_summary["dis_voltage_std"],
                            "dis_voltage_min": dis_summary["dis_voltage_min"],
                            "dis_voltage_max": dis_summary["dis_voltage_max"],
                            "dis_voltage_drop_60s": dis_summary["dis_voltage_drop_60s"],
                            "dis_voltage_slope_300s": dis_summary["dis_voltage_slope_300s"],
                            "dis_current_mean": dis_summary["dis_current_mean"],
                            "dis_current_std": dis_summary["dis_current_std"],
                            "dis_temp_mean": dis_summary["dis_temp_mean"],
                            "dis_temp_std": dis_summary["dis_temp_std"],
                            "dis_temp_min": dis_summary["dis_temp_min"],
                            "dis_temp_max": dis_summary["dis_temp_max"],
                            "dis_temp_rise": dis_summary["dis_temp_rise"],
                            "dis_temp_slope_300s": dis_summary["dis_temp_slope_300s"],
                            "chg_duration_s": chg_info["chg_duration_s"],
                            "chg_cc_duration_s": chg_info["chg_cc_duration_s"],
                            "chg_cv_duration_s": chg_info["chg_cv_duration_s"],
                            "chg_cc_ratio": chg_info["chg_cc_ratio"],
                            "chg_voltage_mean": chg_info["chg_voltage_mean"],
                            "chg_current_mean": chg_info["chg_current_mean"],
                            "chg_temp_mean": chg_info["chg_temp_mean"],
                            "chg_temp_max": chg_info["chg_temp_max"],
                            "chg_temp_rise": chg_info["chg_temp_rise"],
                            "re_ohm": last_valid_imp["re_ohm"],
                            "rct_ohm": last_valid_imp["rct_ohm"],
                        }
                    )

                    # Save downsampled waveform telemetry for benchmark cohort (B0005, B0006, B0007, B0018)
                    if battery_id in BENCHMARK_CELLS:
                        t_w = np.asarray(data["Time"], dtype=float).ravel()
                        v_w = np.asarray(data["Voltage_measured"], dtype=float).ravel()
                        i_w = np.asarray(data["Current_measured"], dtype=float).ravel()
                        temp_w = np.asarray(data["Temperature_measured"], dtype=float).ravel()
                        dt_s = np.diff(t_w, prepend=t_w[0])
                        ah_cum = np.cumsum(np.abs(i_w) * dt_s) / 3600.0
                        tot_ah = float(ah_cum[-1]) if ah_cum[-1] > 0 else dis_summary["capacity_ah"]
                        rel_soc = np.clip(100.0 * (1.0 - ah_cum / tot_ah), 0.0, 100.0)
                        s_idx = np.unique(np.linspace(0, len(t_w) - 1, min(35, len(t_w)), dtype=int))
                        for k in s_idx:
                            timeseries_rows.append(
                                {
                                    "battery_id": battery_id,
                                    "discharge_cycle": dis_seq,
                                    "timestamp": ts.isoformat(),
                                    "elapsed_time_s": float(t_w[k]),
                                    "voltage_v": float(v_w[k]),
                                    "current_a": float(i_w[k]),
                                    "temperature_c": float(temp_w[k]),
                                    "relative_soc_pct": float(rel_soc[k]),
                                    "capacity_ah": dis_summary["capacity_ah"],
                                    "soh_pct": (dis_summary["capacity_ah"] / 2.0) * 100.0,
                                }
                            )

    ops_df = pd.DataFrame(all_ops)
    paired_df = pd.DataFrame(paired_cycles)
    ts_df = pd.DataFrame(timeseries_rows)

    # Duplicate checks
    dup_ops = int(ops_df.duplicated(subset=["battery_id", "operation_type", "timestamp"]).sum())
    dup_paired = int(paired_df.duplicated(subset=["battery_id", "discharge_cycle"]).sum())

    # Outlier investigation (IQR on benchmark cohort capacity & max temp)
    bench_df = paired_df[paired_df["is_benchmark_cell"]].copy().reset_index(drop=True)
    # Re-index sequential valid discharge cycles cleanly per battery
    bench_df["discharge_cycle"] = bench_df.groupby("battery_id").cumcount() + 1

    q1, q3 = bench_df["capacity_ah"].quantile([0.25, 0.75])
    iqr = q3 - q1
    cap_outliers = int(((bench_df["capacity_ah"] < q1 - 1.5 * iqr) | (bench_df["capacity_ah"] > q3 + 1.5 * iqr)).sum())

    tq1, tq3 = bench_df["dis_temp_max"].quantile([0.25, 0.75])
    tiqr = tq3 - tq1
    temp_outliers = int(((bench_df["dis_temp_max"] < tq1 - 1.5 * tiqr) | (bench_df["dis_temp_max"] > tq3 + 1.5 * tiqr)).sum())

    ops_df.to_csv(out_dir / "cleaned_all_operations.csv", index=False)
    paired_df.to_csv(out_dir / "cleaned_all_valid_discharges.csv", index=False)
    bench_df.to_csv(out_dir / "cleaned_benchmark_cycles.csv", index=False)
    ts_df.to_csv(out_dir / "sensor_timeseries.csv", index=False)

    stats = {
        "raw_total_operations": int(len(ops_df)),
        "raw_unique_batteries": int(ops_df["battery_id"].nunique()),
        "raw_charge_cycles": int((ops_df["operation_type"] == "charge").sum()),
        "raw_discharge_cycles": int((ops_df["operation_type"] == "discharge").sum()),
        "raw_impedance_records": int((ops_df["operation_type"] == "impedance").sum()),
        "missing_capacity_count": int(ops_df.loc[ops_df["operation_type"] == "discharge", "is_missing_capacity"].sum()),
        "zero_capacity_count": int(ops_df.loc[ops_df["operation_type"] == "discharge", "is_zero_capacity"].sum()),
        "nonfinite_charge_cycles": int(ops_df.loc[ops_df["operation_type"] == "charge", "has_nonfinite_sensor"].sum()),
        "aborted_charge_cycles": int(ops_df.loc[ops_df["operation_type"] == "charge", "is_aborted_charge"].sum()),
        "duplicate_operations": dup_ops,
        "duplicate_paired_cycles": dup_paired,
        "cleaned_valid_discharges_all_cells": int(len(paired_df)),
        "cleaned_benchmark_cycles": int(len(bench_df)),
        "benchmark_missing_charge_links": int(bench_df["chg_duration_s"].isna().sum()),
        "benchmark_capacity_iqr_outliers": cap_outliers,
        "benchmark_temp_iqr_outliers": temp_outliers,
    }
    with open(out_dir / "cleaning_stats.json", "w", encoding="utf-8") as fp:
        json.dump(stats, fp, indent=2)
    return stats


if __name__ == "__main__":
    summary = run_data_cleaning()
    print(json.dumps(summary, indent=2))
