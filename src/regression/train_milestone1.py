"""Run the real H2 Milestone 1 OLS experiment without accessing test outputs."""

from __future__ import annotations

import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import matplotlib
import numpy as np
import pandas as pd
import scipy
import sklearn
from scipy import sparse
from sklearn.utils.validation import check_is_fitted

from src.data.load_data import load_h2
from src.preprocessing.datasets import load_supervised_data
from src.preprocessing.features import REGRESSION_CATEGORICAL_FEATURES
from src.preprocessing.policies import apply_category_replacements

from .artifact import (
    file_sha256,
    load_baseline_artifact,
    predict_frame,
    save_baseline_artifact,
)
from .constants import (
    EXPECTED_FILE_SHA256,
    FEATURES,
    MODEL_LABEL,
    PREDICTION_POINT,
    TARGET,
    TEAM_COMMIT,
    TEAM_REPOSITORY,
)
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
from .evaluation import (
    metrics_table,
    objective_results,
    regression_metrics,
    subgroup_metrics,
)
from .modeling import make_dummy_pipeline, make_ols_pipeline


PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_ROOT = PROJECT_ROOT / "outputs"
ARTIFACT_PATH = OUTPUT_ROOT / "artifacts" / "milestone1_ols_pipeline.joblib"
ARTIFACT_METADATA_PATH = OUTPUT_ROOT / "artifacts" / "milestone1_ols_metadata.json"
METRICS_PATH = OUTPUT_ROOT / "metrics" / "milestone1_metrics.json"


def _verify_source_hashes() -> dict[str, str]:
    actual = {}
    for relative, expected in EXPECTED_FILE_SHA256.items():
        digest = file_sha256(PROJECT_ROOT / relative)
        actual[relative] = digest
        if digest.lower() != expected.lower():
            raise ValueError(f"Protected input changed: {relative}")
    return actual


def _json_value(value):
    if pd.isna(value):
        return None
    if isinstance(value, np.generic):
        return value.item()
    return value


def _category_audit(model, x_validation: pd.DataFrame) -> tuple[dict, int]:
    preprocessor = model.named_steps["preprocessor"]
    union = preprocessor.named_steps["features"]
    branches = dict(union.transformer_list)
    encoder = branches["categorical"].named_transformers_["categorical"]
    prepared = apply_category_replacements(x_validation)
    output = {}
    for column, known in zip(REGRESSION_CATEGORICAL_FEATURES, encoder.categories_, strict=True):
        unknown = ~prepared[column].isin(set(known.tolist()))
        output[column] = {
            "training_categories": int(len(known)),
            "unknown_validation_categories": sorted(prepared.loc[unknown, column].astype(str).unique().tolist()),
            "unknown_validation_rows": int(unknown.sum()),
        }
    return output, max(item["training_categories"] for item in output.values())


def _children_median(model) -> float:
    preprocessor = model.named_steps["preprocessor"]
    numeric = dict(preprocessor.named_steps["features"].transformer_list)["numeric"]
    return float(numeric.named_transformers_["Children"].named_steps["impute"].statistics_[0])


def _segment_metrics(table: pd.DataFrame, mask: pd.Series) -> dict:
    positional_mask = np.asarray(mask, dtype=bool).reshape(-1)
    if len(positional_mask) != len(table):
        raise ValueError("Segment mask and prediction table must have equal length.")
    selected = table.loc[positional_mask]
    if selected.empty:
        return {"rows": 0, "mae": None, "mse": None, "rmse": None, "r2": None}
    if len(selected) < 2:
        error = float(selected.iloc[0]["actual_adr"] - selected.iloc[0]["predicted_adr"])
        metrics = {"mae": abs(error), "mse": error**2, "rmse": abs(error), "r2": None}
    else:
        metrics = regression_metrics(selected["actual_adr"], selected["predicted_adr"])
    return {"rows": int(len(selected)), **metrics}


def run_experiment() -> dict:
    started = time.perf_counter()
    timestamp = datetime.now(timezone.utc).isoformat()
    source_hashes = _verify_source_hashes()

    payload = load_supervised_data("regression")
    if any(key.endswith("_test") for key in payload):
        raise AssertionError("Milestone 1 loader exposed the final test partition.")
    x_train = payload["X_train"]
    y_train = payload["y_train"]
    x_validation = payload["X_validation"]
    y_validation = payload["y_validation"]
    if tuple(x_train.columns) != FEATURES or tuple(x_validation.columns) != FEATURES:
        raise AssertionError("Regression inputs differ from the approved feature schema.")
    if not x_train.index.equals(y_train.index) or not x_validation.index.equals(y_validation.index):
        raise AssertionError("Features and targets are not aligned.")
    if set(payload["groups_train"]).intersection(set(payload["groups_validation"])):
        raise AssertionError("Duplicate groups cross train and validation.")

    # The source is loaded only to attach audit labels to already-selected
    # train/validation RowIds. No test-row target, prediction or metric is used.
    source = load_h2()
    cancel_train = source.loc[x_train.index, "IsCanceled"].astype(int)
    cancel_validation = source.loc[x_validation.index, "IsCanceled"].astype(int)

    models = {
        "ols": make_ols_pipeline(payload["preprocessor"]),
        "dummy_mean": make_dummy_pipeline(payload["preprocessor"], "mean"),
        "dummy_median": make_dummy_pipeline(payload["preprocessor"], "median"),
    }
    predictions: dict[str, dict[str, np.ndarray]] = {}
    fit_seconds = {}
    results = {}
    for name, model in models.items():
        fit_start = time.perf_counter()
        model.fit(x_train, y_train)
        fit_seconds[name] = time.perf_counter() - fit_start
        check_is_fitted(model)
        predictions[name] = {
            "train": np.asarray(model.predict(x_train), dtype=float),
            "validation": np.asarray(model.predict(x_validation), dtype=float),
        }
        results[name] = {
            "train": regression_metrics(y_train, predictions[name]["train"]),
            "validation": regression_metrics(y_validation, predictions[name]["validation"]),
        }

    ols = models["ols"]
    validation_table = prediction_table(
        x_validation.index,
        y_validation,
        predictions["ols"]["validation"],
        cancel_validation,
    )
    training_table = prediction_table(
        x_train.index,
        y_train,
        predictions["ols"]["train"],
        cancel_train,
    )

    plot_predicted_vs_actual(y_validation, predictions["ols"]["validation"], "validation", OUTPUT_ROOT / "plots" / "predicted_vs_actual_validation.png")
    plot_residuals(y_validation, predictions["ols"]["validation"], "validation", OUTPUT_ROOT / "plots" / "residuals_validation.png")
    plot_residual_distribution(y_validation, predictions["ols"]["validation"], OUTPUT_ROOT / "plots" / "residual_distribution_validation.png")

    write_csv(OUTPUT_ROOT / "diagnostics" / "validation_predictions.csv", validation_table)
    write_csv(
        OUTPUT_ROOT / "diagnostics" / "largest_validation_errors.csv",
        validation_table.sort_values("absolute_error", ascending=False).head(50),
    )
    write_csv(
        OUTPUT_ROOT / "diagnostics" / "largest_training_adr.csv",
        training_table.sort_values("actual_adr", ascending=False).head(50),
    )
    coefficients = coefficient_table(ols)
    write_csv(OUTPUT_ROOT / "diagnostics" / "ols_coefficients.csv", coefficients)

    category_audit, max_categories = _category_audit(ols, x_validation)
    children_median = _children_median(ols)
    transformed_sample = ols.named_steps["preprocessor"].transform(x_train.iloc[:10])
    transformed_is_sparse = bool(sparse.issparse(transformed_sample))
    transformed_feature_count = int(len(ols.named_steps["regressor"].coef_))
    if max_categories > 255:
        raise AssertionError("A categorical feature exceeds the planned HGB max-bin limit.")

    objectives = objective_results({name: result["validation"] for name, result in results.items()})
    ols_train = results["ols"]["train"]
    ols_validation = results["ols"]["validation"]
    generalization = {
        "mae_validation_minus_train": ols_validation["mae"] - ols_train["mae"],
        "rmse_validation_minus_train": ols_validation["rmse"] - ols_train["rmse"],
        "r2_train_minus_validation": ols_train["r2"] - ols_validation["r2"],
        "validation_mae_improvement_over_median_dummy_percent": 100 * (
            1 - ols_validation["mae"] / results["dummy_median"]["validation"]["mae"]
        ),
        "validation_rmse_improvement_over_mean_dummy_percent": 100 * (
            1 - ols_validation["rmse"] / results["dummy_mean"]["validation"]["rmse"]
        ),
    }

    validation_extremes = extreme_diagnostics(validation_table)
    training_extremes = extreme_diagnostics(training_table)
    validation_segments = {
        "zero_nights": _segment_metrics(
            validation_table,
            (x_validation["StaysInWeekendNights"] + x_validation["StaysInWeekNights"]).eq(0),
        ),
        "zero_adr": _segment_metrics(validation_table, validation_table["actual_adr"].eq(0)),
        "adr_at_or_above_training_99th_percentile": _segment_metrics(
            validation_table,
            validation_table["actual_adr"].ge(float(y_train.quantile(0.99))),
        ),
    }

    artifact_internal_metadata = {
        "created_utc": timestamp,
        "train_rows": len(x_train),
        "validation_rows": len(x_validation),
        "validation_metrics": results["ols"]["validation"],
        "final_test_evaluated": False,
    }
    save_baseline_artifact(ols, ARTIFACT_PATH, artifact_internal_metadata)
    restored = load_baseline_artifact(ARTIFACT_PATH)
    restored_predictions = predict_frame(restored, x_validation)
    max_reload_difference = float(np.max(np.abs(restored_predictions - predictions["ols"]["validation"])))
    if max_reload_difference > 1e-12:
        raise AssertionError("Reloaded artifact predictions changed.")

    example_row = x_validation.dropna().iloc[[0]].copy()
    example_record = {column: _json_value(example_row.iloc[0][column]) for column in FEATURES}
    example_path = OUTPUT_ROOT / "artifacts" / "inference_example.json"
    write_json(example_path, example_record)
    example_prediction = float(predict_frame(restored, example_row)[0])

    bundle = {
        "experiment": {
            "model_label": MODEL_LABEL,
            "created_utc": timestamp,
            "prediction_point": PREDICTION_POINT,
            "target_interpretation": "Recorded H2 booking-level ADR; not realized revenue for canceled bookings.",
            "final_test_evaluated": False,
            "elapsed_seconds": time.perf_counter() - started,
        },
        "provenance": {
            "team_repository": TEAM_REPOSITORY,
            "team_commit": TEAM_COMMIT,
            "file_sha256": source_hashes,
            "python": sys.version,
            "platform": platform.platform(),
            "versions": {
                "numpy": np.__version__,
                "pandas": pd.__version__,
                "scipy": scipy.__version__,
                "scikit_learn": sklearn.__version__,
                "matplotlib": matplotlib.__version__,
                "joblib": joblib.__version__,
            },
        },
        "split": {
            "train_rows": int(len(x_train)),
            "validation_rows": int(len(x_validation)),
            "train_duplicate_groups": int(payload["groups_train"].nunique()),
            "validation_duplicate_groups": int(payload["groups_validation"].nunique()),
            "cross_partition_duplicate_groups": 0,
            "loader_exposed_test_outputs": False,
        },
        "preprocessing": {
            "raw_feature_count": len(FEATURES),
            "transformed_feature_count": transformed_feature_count,
            "transformed_output_is_sparse": transformed_is_sparse,
            "children_training_median": children_median,
            "maximum_training_categories_in_one_field": max_categories,
            "category_audit": category_audit,
        },
        "fit_seconds": fit_seconds,
        "metrics": results,
        "metrics_table": metrics_table(results).to_dict(orient="records"),
        "performance_objectives": objectives,
        "generalization": generalization,
        "training_diagnostics": {
            "extremes": training_extremes,
            "cancellation_subgroups": subgroup_metrics(
                y_train,
                predictions["ols"]["train"],
                cancel_train,
            ),
        },
        "validation_diagnostics": {
            "extremes": validation_extremes,
            "cancellation_subgroups": subgroup_metrics(
                y_validation,
                predictions["ols"]["validation"],
                cancel_validation,
            ),
            "quality_segments": validation_segments,
        },
        "artifact": {
            "path": str(ARTIFACT_PATH.relative_to(PROJECT_ROOT)),
            "sha256": file_sha256(ARTIFACT_PATH),
            "maximum_reload_prediction_difference": max_reload_difference,
            "example_input": str(example_path.relative_to(PROJECT_ROOT)),
            "example_prediction": example_prediction,
        },
    }
    write_json(METRICS_PATH, bundle)
    write_json(OUTPUT_ROOT / "diagnostics" / "extreme_analysis.json", {
        "training": training_extremes,
        "validation": validation_extremes,
        "validation_quality_segments": validation_segments,
    })
    artifact_metadata = {
        **artifact_internal_metadata,
        "artifact_sha256": bundle["artifact"]["sha256"],
        "feature_columns": list(FEATURES),
        "prediction_point": PREDICTION_POINT,
        "target": TARGET,
        "example_prediction": example_prediction,
    }
    write_json(ARTIFACT_METADATA_PATH, artifact_metadata)
    return bundle
