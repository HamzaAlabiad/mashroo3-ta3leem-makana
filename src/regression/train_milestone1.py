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
from sklearn.utils.validation import check_is_fitted

from src.data.load_data import load_h2
from src.preprocessing.datasets import load_supervised_data

from .artifact import (
    csv_sha256,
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
    TEAM_COMMIT,
    TEAM_REPOSITORY,
)
from .diagnostics import write_json
from .evaluation import metrics_table, regression_metrics, subgroup_metrics
from .milestone1_reporting import (
    _category_audit as _category_audit,
    _children_median as _children_median,
    _segment_metrics as _segment_metrics,
    collect_baseline_diagnostics,
    write_baseline_reports,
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
        digest = csv_sha256(PROJECT_ROOT / relative)
        actual[relative] = file_sha256(PROJECT_ROOT / relative)
        if digest.lower() != expected.lower():
            raise ValueError(f"Protected input changed: {relative}")
    return actual


def _json_value(value):
    if pd.isna(value):
        return None
    if isinstance(value, np.generic):
        return value.item()
    return value


def run_experiment() -> dict:
    started = time.perf_counter()
    timestamp = datetime.now(timezone.utc).isoformat()
    source_hashes = _verify_source_hashes()

    development = load_supervised_data("regression")
    if any(key.endswith("_test") for key in development):
        raise AssertionError("Milestone 1 loader exposed the final test partition.")
    training_features = development["X_train"]
    training_adr = development["y_train"]
    validation_features = development["X_validation"]
    validation_adr = development["y_validation"]
    if tuple(training_features.columns) != FEATURES or tuple(validation_features.columns) != FEATURES:
        raise AssertionError("Regression inputs differ from the approved feature schema.")
    if not training_features.index.equals(training_adr.index) or not validation_features.index.equals(
        validation_adr.index
    ):
        raise AssertionError("Features and targets are not aligned.")
    if set(development["groups_train"]).intersection(set(development["groups_validation"])):
        raise AssertionError("Duplicate groups cross train and validation.")

    # The source is loaded only to attach audit labels to already-selected
    # train/validation RowIds. No test-row target, prediction or metric is used.
    source = load_h2()
    training_cancellations = source.loc[training_features.index, "IsCanceled"].astype(int)
    validation_cancellations = source.loc[validation_features.index, "IsCanceled"].astype(int)

    preprocessor = development["preprocessor"]
    models = {
        "ols": make_ols_pipeline(preprocessor),
        "dummy_mean": make_dummy_pipeline(preprocessor, "mean"),
        "dummy_median": make_dummy_pipeline(preprocessor, "median"),
    }
    predictions: dict[str, dict[str, np.ndarray]] = {}
    fit_seconds = {}
    results = {}
    for model_name, model in models.items():
        fit_started = time.perf_counter()
        model.fit(training_features, training_adr)
        fit_seconds[model_name] = time.perf_counter() - fit_started
        check_is_fitted(model)
        predictions[model_name] = {
            "train": np.asarray(model.predict(training_features), dtype=float),
            "validation": np.asarray(model.predict(validation_features), dtype=float),
        }
        results[model_name] = {
            "train": regression_metrics(training_adr, predictions[model_name]["train"]),
            "validation": regression_metrics(validation_adr, predictions[model_name]["validation"]),
        }

    ols = models["ols"]
    ols_predictions = predictions["ols"]
    diagnostics = collect_baseline_diagnostics(
        ols,
        development,
        ols_predictions,
        results,
        training_cancellations,
        validation_cancellations,
        OUTPUT_ROOT,
    )

    artifact_internal_metadata = {
        "created_utc": timestamp,
        "train_rows": len(training_features),
        "validation_rows": len(validation_features),
        "validation_metrics": results["ols"]["validation"],
        "final_test_evaluated": False,
    }
    save_baseline_artifact(ols, ARTIFACT_PATH, artifact_internal_metadata)
    restored = load_baseline_artifact(ARTIFACT_PATH)
    restored_predictions = predict_frame(restored, validation_features)
    max_reload_difference = float(np.max(np.abs(restored_predictions - ols_predictions["validation"])))
    if max_reload_difference > 1e-12:
        raise AssertionError("Reloaded artifact predictions changed.")

    example_row = validation_features.dropna().iloc[[0]].copy()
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
            "train_rows": int(len(training_features)),
            "validation_rows": int(len(validation_features)),
            "train_duplicate_groups": int(development["groups_train"].nunique()),
            "validation_duplicate_groups": int(development["groups_validation"].nunique()),
            "cross_partition_duplicate_groups": 0,
            "loader_exposed_test_outputs": False,
        },
        "preprocessing": diagnostics["preprocessing"],
        "fit_seconds": fit_seconds,
        "metrics": results,
        "metrics_table": metrics_table(results).to_dict(orient="records"),
        "performance_objectives": diagnostics["performance_objectives"],
        "generalization": diagnostics["generalization"],
        "training_diagnostics": {
            "extremes": diagnostics["training_extremes"],
            "cancellation_subgroups": subgroup_metrics(
                training_adr,
                ols_predictions["train"],
                training_cancellations,
            ),
        },
        "validation_diagnostics": {
            "extremes": diagnostics["validation_extremes"],
            "cancellation_subgroups": subgroup_metrics(
                validation_adr,
                ols_predictions["validation"],
                validation_cancellations,
            ),
            "quality_segments": diagnostics["validation_quality_segments"],
        },
        "artifact": {
            "path": str(ARTIFACT_PATH.relative_to(PROJECT_ROOT)),
            "sha256": file_sha256(ARTIFACT_PATH),
            "maximum_reload_prediction_difference": max_reload_difference,
            "example_input": str(example_path.relative_to(PROJECT_ROOT)),
            "example_prediction": example_prediction,
        },
    }
    write_baseline_reports(
        bundle,
        artifact_internal_metadata,
        METRICS_PATH,
        OUTPUT_ROOT / "diagnostics" / "extreme_analysis.json",
        ARTIFACT_METADATA_PATH,
    )
    return bundle
