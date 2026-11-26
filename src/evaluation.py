"""Stage 9 & 10: Master Model Evaluation, Comparison Charts & Artifact Saving.

Orchestrates soh_model.py, rul_model.py, and classification_model.py, saves
out-of-sample prediction CSVs, updates models/model_metrics.json, and generates
the 6 required evaluation figures in reports/figures/.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.classification_model import HEALTH_LABELS, train_and_evaluate_classification
from src.preprocessing import get_ml_feature_columns
from src.rul_model import train_and_evaluate_rul
from src.soh_model import train_and_evaluate_soh

FIG_DIR = Path("reports/figures")


def generate_evaluation_charts(
    df: pd.DataFrame,
    logo_df: pd.DataFrame,
    soh_res: dict[str, Any],
    rul_res: dict[str, Any],
    clf_res: dict[str, Any],
    fig_dir: Path = FIG_DIR,
) -> list[str]:
    """Generate the 6 model evaluation plots required in Part 10."""
    fig_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")
    created: list[str] = []

    best_soh = soh_res["best_model"]
    best_rul = rul_res["best_model"]
    best_clf = clf_res["best_model"]

    # 13. Actual vs Predicted SOH
    fig, ax = plt.subplots(figsize=(7.5, 5.2))
    sns.scatterplot(
        data=logo_df,
        x="soh_pct",
        y=f"oof_soh_{best_soh}",
        hue="battery_id",
        alpha=0.75,
        ax=ax,
    )
    mn = min(logo_df["soh_pct"].min(), logo_df[f"oof_soh_{best_soh}"].min())
    mx = max(logo_df["soh_pct"].max(), logo_df[f"oof_soh_{best_soh}"].max())
    ax.plot([mn, mx], [mn, mx], "k--", linewidth=1.3, label="Ideal y = x")
    ax.set_title(f"Actual vs Predicted SOH — {best_soh} (LOGO Out-of-Sample)")
    ax.set_xlabel("Actual SOH (%)")
    ax.set_ylabel("Predicted SOH (%)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(fig_dir / "13_actual_vs_predicted_soh.png", dpi=150)
    plt.close(fig)
    created.append("13_actual_vs_predicted_soh.png")

    # 14. Actual vs Predicted RUL
    rul_plot = logo_df.dropna(subset=["rul_cycles"]).copy()
    fig, ax = plt.subplots(figsize=(7.5, 5.2))
    sns.scatterplot(
        data=rul_plot,
        x="rul_cycles",
        y=f"oof_rul_{best_rul}",
        hue="battery_id",
        alpha=0.75,
        ax=ax,
    )
    rmx = max(rul_plot["rul_cycles"].max(), rul_plot[f"oof_rul_{best_rul}"].max())
    ax.plot([0, rmx], [0, rmx], "k--", linewidth=1.3, label="Ideal y = x")
    ax.set_title(f"Actual vs Predicted RUL — {best_rul} (LOGO Out-of-Sample)")
    ax.set_xlabel("Actual RUL (Discharge Cycles)")
    ax.set_ylabel("Predicted RUL (Discharge Cycles)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(fig_dir / "14_actual_vs_predicted_rul.png", dpi=150)
    plt.close(fig)
    created.append("14_actual_vs_predicted_rul.png")

    # 15. Confusion Matrix (Time-Based & LOGO side by side)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    for ax, split_label, key in [
        (axes[0], "Time-Based 80/20 Split", "time_based_metrics"),
        (axes[1], "Leave-One-Battery-Out (LOGO)", "logo_metrics"),
    ]:
        cm = np.array(clf_res[key][best_clf]["confusion_matrix"])
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=HEALTH_LABELS,
            yticklabels=HEALTH_LABELS,
            ax=ax,
        )
        ax.set_title(f"{best_clf}\n({split_label})")
        ax.set_xlabel("Predicted Class")
        ax.set_ylabel("Actual Class")
    fig.tight_layout()
    fig.savefig(fig_dir / "15_confusion_matrix.png", dpi=150)
    plt.close(fig)
    created.append("15_confusion_matrix.png")

    # 16. Feature Importance (Top 12 SOH & Risk)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    for ax, title, imp_list in [
        (axes[0], "Top 12 Predictors — SOH (Random Forest)", soh_res["feature_importance"][:12][::-1]),
        (axes[1], "Top 12 Predictors — Health-State Risk (Random Forest)", clf_res["feature_importance"][:12][::-1]),
    ]:
        imp_df = pd.DataFrame(imp_list)
        ax.barh(imp_df["feature"], imp_df["importance"], color="#2563eb")
        ax.set_title(title)
        ax.set_xlabel("Feature Importance")
    fig.tight_layout()
    fig.savefig(fig_dir / "16_feature_importance.png", dpi=150)
    plt.close(fig)
    created.append("16_feature_importance.png")

    # 17. Regression Model Comparison (RMSE & R2 on LOGO)
    soh_comp = pd.DataFrame(
        [{"Model": k, "RMSE (%)": v["rmse"], "R2": v["r2"]} for k, v in soh_res["logo_metrics"].items()]
    )
    rul_comp = pd.DataFrame(
        [{"Model": k, "RMSE (cycles)": v["rmse"], "R2": v["r2"]} for k, v in rul_res["logo_metrics"].items()]
    )
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    sns.barplot(data=soh_comp, x="Model", y="RMSE (%)", hue="Model", legend=False, palette="Blues_d", ax=axes[0])
    axes[0].set_title("SOH Regression Comparison — LOGO RMSE (%) [Lower is Better]")
    axes[0].tick_params(axis="x", rotation=15)
    sns.barplot(data=rul_comp, x="Model", y="RMSE (cycles)", hue="Model", legend=False, palette="Oranges_d", ax=axes[1])
    axes[1].set_title("RUL Regression Comparison — LOGO RMSE (Cycles) [Lower is Better]")
    axes[1].tick_params(axis="x", rotation=15)
    fig.tight_layout()
    fig.savefig(fig_dir / "17_regression_model_comparison.png", dpi=150)
    plt.close(fig)
    created.append("17_regression_model_comparison.png")

    # 18. Classification Model Comparison (Time-Based vs LOGO Macro F1 & Accuracy)
    rows = []
    for split_name, key in [("Time-Based 80/20", "time_based_metrics"), ("LOGO Unseen Cell", "logo_metrics")]:
        for model_name, vals in clf_res[key].items():
            rows.append(
                {
                    "Model": model_name,
                    "Validation": split_name,
                    "Accuracy": vals["accuracy"],
                    "Macro F1": vals["f1_macro"],
                }
            )
    clf_comp = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(9, 4.8))
    sns.barplot(data=clf_comp, x="Model", y="Macro F1", hue="Validation", palette="Set2", ax=ax)
    ax.set_ylim(0, 1.05)
    ax.set_title("Health-State Classification Model Comparison (Macro F1-Score)")
    ax.set_ylabel("Macro F1-Score")
    fig.tight_layout()
    fig.savefig(fig_dir / "18_classification_model_comparison.png", dpi=150)
    plt.close(fig)
    created.append("18_classification_model_comparison.png")

    return created


def run_all_training_and_evaluation(
    dataset_path: Path = Path("data/processed/battery_modeling_dataset.csv"),
    models_dir: Path = Path("models"),
    out_dir: Path = Path("data/processed"),
) -> dict[str, Any]:
    """Run SOH, RUL, and Classification training, save artifacts and charts."""
    df = pd.read_csv(dataset_path)
    features = get_ml_feature_columns()

    soh_res = train_and_evaluate_soh(df, models_dir=models_dir)
    rul_res = train_and_evaluate_rul(df, models_dir=models_dir)
    clf_res = train_and_evaluate_classification(df, models_dir=models_dir)

    # Assemble LOGO out-of-sample dataframe
    logo_df = df[
        [
            "battery_id",
            "discharge_cycle",
            "timestamp",
            "capacity_ah",
            "soh_pct",
            "rul_cycles",
            "health_state",
            "health_risk_code",
        ]
    ].copy()
    for name, preds in soh_res["logo_oof"].items():
        logo_df[f"oof_soh_{name}"] = preds
    for name, preds in clf_res["logo_oof"].items():
        logo_df[f"oof_risk_{name}"] = preds

    df_rul = rul_res["df_rul"]
    rul_map = pd.DataFrame({"battery_id": df_rul["battery_id"], "discharge_cycle": df_rul["discharge_cycle"]})
    for name, preds in rul_res["logo_oof"].items():
        rul_map[f"oof_rul_{name}"] = preds
    logo_df = logo_df.merge(rul_map, on=["battery_id", "discharge_cycle"], how="left")

    b7_mask = logo_df["battery_id"] == "B0007"
    logo_df.loc[b7_mask, "pred_rul_censored_b0007"] = np.clip(
        rul_res["final_pipe"].predict(df.loc[df["battery_id"] == "B0007", features]), 0.0, None
    )

    soh_res["time_preds"].to_csv(out_dir / "time_split_soh_predictions.csv", index=False)
    rul_res["time_preds"].to_csv(out_dir / "time_split_rul_predictions.csv", index=False)
    clf_res["time_preds"].to_csv(out_dir / "time_split_risk_predictions.csv", index=False)
    logo_df.to_csv(out_dir / "logo_oof_predictions.csv", index=False)

    charts = generate_evaluation_charts(df, logo_df, soh_res, rul_res, clf_res)

    summary = {
        "dataset_summary": {
            "total_discharge_cycles": int(len(df)),
            "batteries": sorted(df["battery_id"].unique().tolist()),
            "rul_batteries": sorted(df_rul["battery_id"].unique().tolist()),
            "eol_threshold_ah": 1.40,
            "nominal_capacity_ah": 2.00,
            "feature_count": len(features),
            "features": features,
            "health_labels": HEALTH_LABELS,
        },
        "best_models": {
            "soh": soh_res["best_model"],
            "rul": rul_res["best_model"],
            "risk": clf_res["best_model"],
        },
        "time_based_validation": {
            "description": "Chronological split: first 80% cycles -> last 20% for SOH & Risk; first 60% -> last 40% for RUL",
            "soh": soh_res["time_based_metrics"],
            "rul": rul_res["time_based_metrics"],
            "risk": clf_res["time_based_metrics"],
        },
        "logo_validation": {
            "description": "Leave-One-Battery-Out cross-validation across unseen battery cells",
            "soh": soh_res["logo_metrics"],
            "rul": rul_res["logo_metrics"],
            "risk": clf_res["logo_metrics"],
        },
        "feature_importances": {
            "soh": soh_res["feature_importance"],
            "rul": rul_res["feature_importance"],
            "risk": clf_res["feature_importance"],
        },
        "model_parameters": {
            "soh": soh_res["model_params"],
            "rul": rul_res["model_params"],
            "risk": clf_res["model_params"],
        },
        "evaluation_charts": charts,
    }

    with open(models_dir / "model_metrics.json", "w", encoding="utf-8") as fp:
        json.dump(summary, fp, indent=2)

    return summary


if __name__ == "__main__":
    out = run_all_training_and_evaluation()
    print("Best models:", out["best_models"])
    print("Evaluation charts:", out["evaluation_charts"])
