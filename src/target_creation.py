"""Stage 7: Target Variable Creation (SOH, RUL, and Health-State Classification).

Implements Part 8 specifications:
- SOH = (Current Capacity / 2.00 Ah) * 100 (unclipped)
- EOL Threshold = 1.40 Ah (70% of 2.00 Ah nominal capacity)
- Sequential discharge-cycle RUL distinguishing first vs permanent EOL crossing
- Health-State labels:
  * Healthy: SOH >= 80%
  * Moderate: 70% <= SOH < 80%
  * Critical: SOH < 70%
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

NOMINAL_CAPACITY_AH = 2.00
EOL_CAPACITY_AH = 1.40
HEALTH_CLASSES = ["Healthy", "Moderate", "Critical"]


def classify_health_state(soh_pct: float) -> tuple[str, int]:
    """Map SOH (%) into derived battery health-state categories."""
    if soh_pct >= 80.0:
        return "Healthy", 0
    if soh_pct >= 70.0:
        return "Moderate", 1
    return "Critical", 2


def run_target_creation(
    in_path: Path = Path("data/processed/battery_features_engineered.csv"),
    out_path: Path = Path("data/processed/battery_modeling_dataset.csv"),
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Compute SOH, RUL (with first vs permanent EOL check), and health-state targets."""
    df = pd.read_csv(in_path)
    df = df.sort_values(["battery_id", "discharge_cycle"]).reset_index(drop=True)

    # 8.1 Unclipped SOH (%) relative to verified 2.00 Ah nominal capacity
    df["nominal_capacity_ah"] = NOMINAL_CAPACITY_AH
    df["soh_pct"] = (df["capacity_ah"] / NOMINAL_CAPACITY_AH) * 100.0
    df["soh_fade_pct_per_cycle"] = (df["capacity_fade_per_cycle"] / NOMINAL_CAPACITY_AH) * 100.0

    # 8.3 Health-state classification targets
    mapped = df["soh_pct"].apply(classify_health_state)
    df["health_state"] = [m[0] for m in mapped]
    df["health_risk_code"] = [m[1] for m in mapped]

    # 8.2 RUL calculation distinguishing first EOL crossing vs permanent EOL crossing
    eol_meta: list[dict[str, Any]] = []
    df["first_eol_cycle"] = np.nan
    df["permanent_eol_cycle"] = np.nan
    df["eol_cycle"] = np.nan
    df["rul_cycles"] = np.nan

    for bid, grp in df.groupby("battery_id", sort=False):
        idx = grp.index
        caps = grp["capacity_ah"].to_numpy()
        cycs = grp["discharge_cycle"].to_numpy()

        c0 = float(caps[0])
        df.loc[idx, "initial_capacity_ah"] = c0
        df.loc[idx, "soh_vs_initial_pct"] = (caps / c0) * 100.0

        below_eol = caps <= EOL_CAPACITY_AH
        first_eol = int(cycs[np.where(below_eol)[0][0]]) if np.any(below_eol) else np.nan

        # Permanent crossing: cycle from which all remaining cycles stay <= 1.40 Ah (or last sustained cross)
        perm_eol = np.nan
        if np.any(below_eol):
            for pos in range(len(caps)):
                if np.all(below_eol[pos:]):
                    perm_eol = int(cycs[pos])
                    break

        df.loc[idx, "first_eol_cycle"] = first_eol
        df.loc[idx, "permanent_eol_cycle"] = perm_eol
        df.loc[idx, "eol_cycle"] = first_eol
        if np.isfinite(first_eol):
            df.loc[idx, "rul_cycles"] = np.maximum(0.0, float(first_eol) - cycs)

        eol_meta.append(
            {
                "battery_id": bid,
                "total_cycles": int(len(grp)),
                "initial_capacity_ah": round(c0, 4),
                "min_capacity_ah": round(float(np.min(caps)), 4),
                "first_eol_cycle": int(first_eol) if np.isfinite(first_eol) else None,
                "permanent_eol_cycle": int(perm_eol) if np.isfinite(perm_eol) else None,
            }
        )

    df.to_csv(out_path, index=False)
    # Also keep compatibility copy at battery_features.csv
    df.to_csv(Path("data/processed/battery_features.csv"), index=False)

    summary = {
        "total_rows": int(len(df)),
        "soh_min": round(float(df["soh_pct"].min()), 2),
        "soh_max": round(float(df["soh_pct"].max()), 2),
        "health_state_counts": df["health_state"].value_counts().to_dict(),
        "eol_summary": eol_meta,
        "rul_labeled_rows": int(df["rul_cycles"].notna().sum()),
    }
    return df, summary


if __name__ == "__main__":
    out_df, info = run_target_creation()
    print("Saved battery_modeling_dataset.csv:", out_df.shape)
    print("SOH range:", info["soh_min"], "to", info["soh_max"])
    print("Health states:", info["health_state_counts"])
    print("EOL summary:", info["eol_summary"])
