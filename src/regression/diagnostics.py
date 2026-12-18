"""Plots and diagnostic tables for ADR regression."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from .evaluation import regression_metrics


def _save_figure(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(path, dpi=160, bbox_inches="tight")
    plt.close()


def plot_predicted_vs_actual(
    y_true, y_pred, partition: str, path: Path, model_label: str = "OLS",
) -> None:
    actual = np.asarray(y_true, dtype=float)
    predicted = np.asarray(y_pred, dtype=float)
    fig, ax = plt.subplots(figsize=(7.2, 5.6))
    ax.scatter(actual, predicted, s=9, alpha=0.25, edgecolors="none")
    lower = float(min(actual.min(), predicted.min()))
    upper = float(max(actual.max(), predicted.max()))
    ax.plot([lower, upper], [lower, upper], color="#c62828", linewidth=1.5, label="Ideal")
    ax.set(title=f"{model_label} predicted vs actual ADR - {partition}", xlabel="Actual ADR", ylabel="Predicted ADR")
    ax.legend()
    ax.grid(alpha=0.2)
    _save_figure(path)


def plot_residuals(
    y_true, y_pred, partition: str, path: Path, model_label: str = "OLS",
) -> None:
    actual = np.asarray(y_true, dtype=float)
    predicted = np.asarray(y_pred, dtype=float)
    residuals = actual - predicted
    fig, ax = plt.subplots(figsize=(7.2, 5.6))
    ax.scatter(predicted, residuals, s=9, alpha=0.25, edgecolors="none")
    ax.axhline(0, color="#c62828", linewidth=1.5)
    ax.set(title=f"{model_label} residuals vs predictions - {partition}", xlabel="Predicted ADR", ylabel="Residual (actual - predicted)")
    ax.grid(alpha=0.2)
    _save_figure(path)


def plot_residual_distribution(
    y_true,
    y_pred,
    path: Path,
    *,
    partition: str = "validation",
    model_label: str | None = None,
) -> None:
    residuals = np.asarray(y_true, dtype=float) - np.asarray(y_pred, dtype=float)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    axes[0].hist(residuals, bins=80, color="#1565c0", alpha=0.85)
    axes[0].axvline(0, color="#c62828", linewidth=1.2)
    prefix = f"{model_label} {partition}" if model_label else partition.capitalize()
    axes[0].set(title=f"{prefix} residual distribution", xlabel="Residual", ylabel="Bookings")
    stats.probplot(residuals, dist="norm", plot=axes[1])
    axes[1].set_title(f"{prefix} residual normal Q-Q plot")
    _save_figure(path)


def plot_model_comparison(table: pd.DataFrame, path: Path) -> None:
    """Plot validation metrics for the baseline and tuned candidates."""
    required = {"candidate", "mae", "rmse", "r2"}
    if not required.issubset(table.columns) or table.empty:
        raise ValueError("Model comparison table is incomplete.")
    ordered = table.sort_values("mae", ascending=True).reset_index(drop=True)
    labels = ordered["candidate"].tolist()
    positions = np.arange(len(ordered))
    fig, axes = plt.subplots(1, 3, figsize=(15, max(5.2, 0.55 * len(ordered))))
    for ax, metric, title, color in [
        (axes[0], "mae", "Validation MAE (lower is better)", "#1565c0"),
        (axes[1], "rmse", "Validation RMSE (lower is better)", "#2e7d32"),
        (axes[2], "r2", "Validation R² (higher is better)", "#6a1b9a"),
    ]:
        values = ordered[metric].to_numpy(dtype=float)
        ax.barh(positions, values, color=color, alpha=0.85)
        ax.set_yticks(positions, labels if ax is axes[0] else [])
        ax.invert_yaxis()
        ax.set_title(title)
        ax.grid(axis="x", alpha=0.2)
    _save_figure(path)


def prediction_table(indices, y_true, y_pred, cancellation) -> pd.DataFrame:
    table = pd.DataFrame({
        "RowId": np.asarray(indices, dtype=int),
        "actual_adr": np.asarray(y_true, dtype=float),
        "predicted_adr": np.asarray(y_pred, dtype=float),
        "is_canceled": np.asarray(cancellation, dtype=int),
    })
    table["residual"] = table["actual_adr"] - table["predicted_adr"]
    table["absolute_error"] = table["residual"].abs()
    table["squared_error"] = table["residual"].pow(2)
    return table


def extreme_diagnostics(table: pd.DataFrame) -> dict:
    count = len(table)
    cutoff = max(1, int(np.ceil(count * 0.01)))
    sorted_errors = table.sort_values("squared_error", ascending=False)
    total_sse = float(table["squared_error"].sum())
    top_sse = float(sorted_errors.head(cutoff)["squared_error"].sum())
    actual = table["actual_adr"]
    summary = {
        "rows": count,
        "actual_quantiles": {
            str(q): float(actual.quantile(q)) for q in [0, 0.5, 0.9, 0.95, 0.99, 0.999, 1]
        },
        "zero_adr_rows": int(actual.eq(0).sum()),
        "top_1_percent_error_rows": cutoff,
        "top_1_percent_share_of_sse": float(top_sse / total_sse) if total_sse else 0.0,
    }
    remaining_rows = table.loc[actual.ne(actual.max())]
    metrics_without_maximum = None
    if not remaining_rows.empty:
        metrics_without_maximum = regression_metrics(
            remaining_rows["actual_adr"], remaining_rows["predicted_adr"],
        )
    summary["metrics_without_largest_actual"] = metrics_without_maximum
    return summary


def coefficient_table(model) -> pd.DataFrame:
    preprocessor = model.named_steps["preprocessor"]
    names = preprocessor.get_feature_names_out()
    coefficients = np.asarray(model.named_steps["regressor"].coef_, dtype=float)
    if len(names) != len(coefficients):
        raise ValueError("Coefficient and transformed-feature counts differ.")
    table = pd.DataFrame({"feature": names, "coefficient": coefficients})
    table["absolute_coefficient"] = table["coefficient"].abs()
    return table.sort_values("absolute_coefficient", ascending=False).reset_index(drop=True)


def write_json(path: Path, content) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        json.dump(content, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def write_csv(path: Path, table: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, index=False, quoting=csv.QUOTE_MINIMAL, lineterminator="\n")
