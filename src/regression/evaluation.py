"""Metric calculations and comparisons for ADR regression."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def regression_metrics(y_true, y_pred) -> dict[str, float]:
    """Return the four approved metrics after strict alignment checks."""
    actual = np.asarray(y_true, dtype=float).reshape(-1)
    predicted = np.asarray(y_pred, dtype=float).reshape(-1)
    if actual.shape != predicted.shape or actual.size == 0:
        raise ValueError("Actual and predicted values must be nonempty and aligned.")
    if not np.isfinite(actual).all() or not np.isfinite(predicted).all():
        raise ValueError("Metrics require finite actual and predicted values.")
    mse = float(mean_squared_error(actual, predicted))
    return {
        "mae": float(mean_absolute_error(actual, predicted)),
        "mse": mse,
        "rmse": float(np.sqrt(mse)),
        "r2": float(r2_score(actual, predicted)),
    }


def metrics_table(results: Mapping[str, Mapping[str, Mapping[str, float]]]) -> pd.DataFrame:
    rows = []
    for model_name, partitions in results.items():
        for partition, metrics in partitions.items():
            rows.append({"model": model_name, "partition": partition, **metrics})
    return pd.DataFrame(rows).sort_values(["model", "partition"]).reset_index(drop=True)


def subgroup_metrics(y_true, y_pred, labels: pd.Series) -> dict[str, dict[str, float]]:
    actual = pd.Series(np.asarray(y_true, dtype=float), index=labels.index)
    predicted = pd.Series(np.asarray(y_pred, dtype=float), index=labels.index)
    output = {}
    for value in sorted(labels.dropna().unique().tolist()):
        mask = labels.eq(value)
        output[str(value)] = {
            "rows": int(mask.sum()),
            **regression_metrics(actual.loc[mask], predicted.loc[mask]),
        }
    return output


def objective_results(validation: Mapping[str, Mapping[str, float]]) -> dict[str, dict]:
    ols = validation["ols"]
    mean = validation["dummy_mean"]
    median = validation["dummy_median"]
    return {
        "ols_mae_below_median_dummy": {
            "met": bool(ols["mae"] < median["mae"]),
            "ols": ols["mae"],
            "comparator": median["mae"],
        },
        "ols_rmse_below_mean_dummy": {
            "met": bool(ols["rmse"] < mean["rmse"]),
            "ols": ols["rmse"],
            "comparator": mean["rmse"],
        },
        "ols_positive_r2": {
            "met": bool(ols["r2"] > 0),
            "ols": ols["r2"],
            "comparator": 0.0,
        },
    }
