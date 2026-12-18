"""Build Milestone 1 OLS diagnostics from fitted pipelines and predictions."""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

from src.preprocessing.features import REGRESSION_CATEGORICAL_FEATURES
from src.preprocessing.policies import apply_category_replacements

from .constants import FEATURES, PREDICTION_POINT, TARGET
from .diagnostics import (
    coefficient_table,
    extreme_diagnostics,
    plot_predicted_vs_actual,
    plot_residual_distribution,
    plot_residuals,
    prediction_table,
    write_csv,
    write_json,
)
from .evaluation import objective_results, regression_metrics


def _category_audit(model, x_validation: pd.DataFrame) -> tuple[dict, int]:
    preprocessor = model.named_steps["preprocessor"]
    branches = dict(preprocessor.named_steps["features"].transformer_list)
    encoder = branches["categorical"].named_transformers_["categorical"]
    validation_categories = apply_category_replacements(x_validation)
    audit = {}
    for column, known_categories in zip(
        REGRESSION_CATEGORICAL_FEATURES, encoder.categories_, strict=True,
    ):
        unknown = ~validation_categories[column].isin(set(known_categories.tolist()))
        unknown_values = validation_categories.loc[unknown, column].astype(str).unique()
        audit[column] = {
            "training_categories": int(len(known_categories)),
            "unknown_validation_categories": sorted(unknown_values.tolist()),
            "unknown_validation_rows": int(unknown.sum()),
        }
    return audit, max(item["training_categories"] for item in audit.values())


def _children_median(model) -> float:
    preprocessor = model.named_steps["preprocessor"]
    numeric = dict(preprocessor.named_steps["features"].transformer_list)["numeric"]
    imputer = numeric.named_transformers_["Children"].named_steps["impute"]
    return float(imputer.statistics_[0])


def _segment_metrics(table: pd.DataFrame, mask: pd.Series) -> dict:
    positional_mask = np.asarray(mask, dtype=bool).reshape(-1)
    if len(positional_mask) != len(table):
        raise ValueError("Segment mask and prediction table must have equal length.")
    segment = table.loc[positional_mask]
    if segment.empty:
        return {"rows": 0, "mae": None, "mse": None, "rmse": None, "r2": None}
    if len(segment) < 2:
        row = segment.iloc[0]
        error = float(row["actual_adr"] - row["predicted_adr"])
        metrics = {"mae": abs(error), "mse": error**2, "rmse": abs(error), "r2": None}
    else:
        metrics = regression_metrics(segment["actual_adr"], segment["predicted_adr"])
    return {"rows": int(len(segment)), **metrics}


def collect_baseline_diagnostics(
    ols,
    development: dict,
    ols_predictions: dict,
    results: dict,
    training_cancellations: pd.Series,
    validation_cancellations: pd.Series,
    output_root: Path,
) -> dict:
    """Write OLS plots and tables, then summarize the fitted preprocessing and errors."""
    validation_features = development["X_validation"]
    validation_adr = development["y_validation"]
    training_features = development["X_train"]
    training_adr = development["y_train"]
    validation_predictions = ols_predictions["validation"]
    validation_table = prediction_table(
        validation_features.index, validation_adr, validation_predictions, validation_cancellations,
    )
    training_table = prediction_table(
        training_features.index, training_adr, ols_predictions["train"], training_cancellations,
    )

    plot_directory = output_root / "plots"
    plot_predicted_vs_actual(
        validation_adr, validation_predictions, "validation",
        plot_directory / "predicted_vs_actual_validation.png",
    )
    plot_residuals(
        validation_adr, validation_predictions, "validation",
        plot_directory / "residuals_validation.png",
    )
    plot_residual_distribution(
        validation_adr, validation_predictions, plot_directory / "residual_distribution_validation.png",
    )

    diagnostics_directory = output_root / "diagnostics"
    write_csv(diagnostics_directory / "validation_predictions.csv", validation_table)
    write_csv(
        diagnostics_directory / "largest_validation_errors.csv",
        validation_table.sort_values("absolute_error", ascending=False).head(50),
    )
    write_csv(
        diagnostics_directory / "largest_training_adr.csv",
        training_table.sort_values("actual_adr", ascending=False).head(50),
    )
    coefficients = coefficient_table(ols)
    write_csv(diagnostics_directory / "ols_coefficients.csv", coefficients)

    category_audit, max_categories = _category_audit(ols, validation_features)
    children_median = _children_median(ols)
    transformed_sample = ols.named_steps["preprocessor"].transform(training_features.iloc[:10])
    transformed_is_sparse = bool(sparse.issparse(transformed_sample))
    transformed_feature_count = int(len(ols.named_steps["regressor"].coef_))
    if max_categories > 255:
        raise AssertionError("A categorical feature exceeds the planned HGB max-bin limit.")

    objectives = objective_results({name: result["validation"] for name, result in results.items()})
    training_metrics = results["ols"]["train"]
    validation_metrics = results["ols"]["validation"]
    generalization = {
        "mae_validation_minus_train": validation_metrics["mae"] - training_metrics["mae"],
        "rmse_validation_minus_train": validation_metrics["rmse"] - training_metrics["rmse"],
        "r2_train_minus_validation": training_metrics["r2"] - validation_metrics["r2"],
        "validation_mae_improvement_over_median_dummy_percent": 100 * (
            1 - validation_metrics["mae"] / results["dummy_median"]["validation"]["mae"]
        ),
        "validation_rmse_improvement_over_mean_dummy_percent": 100 * (
            1 - validation_metrics["rmse"] / results["dummy_mean"]["validation"]["rmse"]
        ),
    }

    validation_extremes = extreme_diagnostics(validation_table)
    training_extremes = extreme_diagnostics(training_table)
    validation_nights = (
        validation_features["StaysInWeekendNights"] + validation_features["StaysInWeekNights"]
    )
    validation_segments = {
        "zero_nights": _segment_metrics(validation_table, validation_nights.eq(0)),
        "zero_adr": _segment_metrics(validation_table, validation_table["actual_adr"].eq(0)),
        "adr_at_or_above_training_99th_percentile": _segment_metrics(
            validation_table,
            validation_table["actual_adr"].ge(float(training_adr.quantile(0.99))),
        ),
    }
    return {
        "preprocessing": {
            "raw_feature_count": len(FEATURES),
            "transformed_feature_count": transformed_feature_count,
            "transformed_output_is_sparse": transformed_is_sparse,
            "children_training_median": children_median,
            "maximum_training_categories_in_one_field": max_categories,
            "category_audit": category_audit,
        },
        "performance_objectives": objectives,
        "generalization": generalization,
        "training_extremes": training_extremes,
        "validation_extremes": validation_extremes,
        "validation_quality_segments": validation_segments,
    }


def write_baseline_reports(
    bundle: dict,
    artifact_internal_metadata: dict,
    metrics_path: Path,
    extreme_analysis_path: Path,
    artifact_metadata_path: Path,
) -> None:
    write_json(metrics_path, bundle)
    write_json(extreme_analysis_path, {
        "training": bundle["training_diagnostics"]["extremes"],
        "validation": bundle["validation_diagnostics"]["extremes"],
        "validation_quality_segments": bundle["validation_diagnostics"]["quality_segments"],
    })
    artifact_metadata = {
        **artifact_internal_metadata,
        "artifact_sha256": bundle["artifact"]["sha256"],
        "feature_columns": list(FEATURES),
        "prediction_point": PREDICTION_POINT,
        "target": TARGET,
        "example_prediction": bundle["artifact"]["example_prediction"],
    }
    write_json(artifact_metadata_path, artifact_metadata)
