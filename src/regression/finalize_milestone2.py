"""Freeze the selected ADR model and perform the single final-test evaluation."""

from __future__ import annotations

import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from src.preprocessing.datasets import load_supervised_data, load_supervised_test_data

from .artifact import (
    current_source_revision,
    file_sha256,
    load_regression_artifact,
    predict_frame,
    read_json as _read_json,
    save_regression_artifact,
)
from .constants import (
    FEATURES,
    MILESTONE2_ARTIFACT_PATH as ARTIFACT_PATH,
    MILESTONE2_EXAMPLE_PATH as EXAMPLE_PATH,
    MILESTONE2_FINAL_RESULTS_PATH as FINAL_RESULTS_PATH,
    MILESTONE2_OUTPUT_ROOT as OUTPUT_ROOT,
    MILESTONE2_PCA_RESULTS_PATH as PCA_RESULTS_PATH,
    MILESTONE2_VALIDATION_RESULTS_PATH as VALIDATION_RESULTS_PATH,
    MODEL_LABELS,
    PREDICTION_POINT,
    PROJECT_ROOT,
    TARGET,
)
from .diagnostics import (
    extreme_diagnostics,
    plot_predicted_vs_actual,
    plot_residual_distribution,
    plot_residuals,
    prediction_table,
    write_csv,
    write_json,
)
from .evaluation import regression_metrics
from .model_selection import build_selected_model as _build_selected_model
from .model_selection import freeze_selection as _freeze_selection


PREDICTIONS_PATH = PROJECT_ROOT / "outputs" / "diagnostics" / "milestone2_final_test_predictions.csv"


def _current_revision() -> str:
    return current_source_revision(PROJECT_ROOT)


def run_final_evaluation(*, confirm_final_test: bool = False) -> dict:
    if not confirm_final_test:
        raise ValueError("Final-test evaluation requires explicit confirmation.")
    if FINAL_RESULTS_PATH.exists():
        raise FileExistsError(
            "Final-test results already exist; repeated evaluation is intentionally blocked."
        )
    validation_results = _read_json(VALIDATION_RESULTS_PATH)
    pca_results = _read_json(PCA_RESULTS_PATH)
    selection = _freeze_selection(validation_results, pca_results)
    revision = _current_revision()

    development = load_supervised_data("regression")
    final_test = load_supervised_test_data("regression")
    development_features = pd.concat(
        [development["X_train"], development["X_validation"]], axis=0,
    )
    development_adr = pd.concat(
        [development["y_train"], development["y_validation"]], axis=0,
    )
    development_groups = set(development["groups_train"]) | set(
        development["groups_validation"]
    )
    if development_groups.intersection(set(final_test["groups_test"])):
        raise AssertionError("A duplicate group crosses development and final test.")
    test_features = final_test["X_test"]
    if tuple(development_features.columns) != FEATURES or tuple(test_features.columns) != FEATURES:
        raise AssertionError("Final-evaluation feature schema changed.")

    model = _build_selected_model(selection, development["preprocessor"])
    fit_started = time.perf_counter()
    model.fit(development_features, development_adr)
    fit_seconds = time.perf_counter() - fit_started
    model_label = f"Milestone 2 final {MODEL_LABELS[selection['model']]}"
    metadata = {
        "selection": selection,
        "development_rows": int(len(development_features)),
        "source_revision": revision,
        "final_test_metrics_in_artifact": False,
    }
    save_regression_artifact(
        model,
        ARTIFACT_PATH,
        metadata,
        model_label=model_label,
        team_commit=revision,
    )

    example_row = development["X_validation"].dropna().iloc[[0]].copy()
    example_record = {
        column: (value.item() if isinstance(value, np.generic) else value)
        for column, value in example_row.iloc[0].items()
    }
    write_json(EXAMPLE_PATH, example_record)
    restored = load_regression_artifact(ARTIFACT_PATH)
    original_example = np.asarray(model.predict(example_row), dtype=float)
    restored_example = predict_frame(restored, example_row)
    reload_difference = float(np.max(np.abs(original_example - restored_example)))
    if reload_difference > 1e-12:
        raise AssertionError("Reloaded final artifact changed its prediction.")

    development_predictions = np.asarray(model.predict(development_features), dtype=float)
    test_predictions = np.asarray(model.predict(test_features), dtype=float)
    development_metrics = regression_metrics(development_adr, development_predictions)
    test_adr = final_test["y_test"]
    test_metrics = regression_metrics(test_adr, test_predictions)
    test_table = prediction_table(
        test_features.index,
        test_adr,
        test_predictions,
        np.zeros(len(test_features), dtype=int),
    ).drop(columns="is_canceled")
    write_csv(PREDICTIONS_PATH, test_table)
    plot_predicted_vs_actual(
        test_adr, test_predictions, "final test",
        OUTPUT_ROOT / "milestone2_final_predicted_vs_actual.png",
        model_label=MODEL_LABELS[selection["model"]],
    )
    plot_residuals(
        test_adr, test_predictions, "final test",
        OUTPUT_ROOT / "milestone2_final_residuals.png",
        model_label=MODEL_LABELS[selection["model"]],
    )
    plot_residual_distribution(
        test_adr,
        test_predictions,
        OUTPUT_ROOT / "milestone2_final_residual_distribution.png",
        partition="final test",
        model_label=MODEL_LABELS[selection["model"]],
    )
    bundle = {
        "experiment": {
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "prediction_point": PREDICTION_POINT,
            "target": TARGET,
            "source_revision": revision,
            "final_test_evaluated": True,
            "final_test_evaluation_count": 1,
        },
        "selection": selection,
        "data": {
            "development_rows": int(len(development_features)),
            "test_rows": int(len(test_features)),
            "development_test_group_overlap": 0,
        },
        "fit_seconds": fit_seconds,
        "metrics": {
            "development": development_metrics,
            "final_test": test_metrics,
        },
        "diagnostics": {
            "final_test_extremes": extreme_diagnostics(test_table),
        },
        "artifact": {
            "path": str(ARTIFACT_PATH.relative_to(PROJECT_ROOT)),
            "sha256": file_sha256(ARTIFACT_PATH),
            "model_label": model_label,
            "reload_prediction_difference": reload_difference,
            "example_input": str(EXAMPLE_PATH.relative_to(PROJECT_ROOT)),
            "example_prediction": float(restored_example[0]),
        },
        "selection_evidence": {
            "validation_results_sha256": file_sha256(VALIDATION_RESULTS_PATH),
            "pca_results_sha256": file_sha256(PCA_RESULTS_PATH),
        },
    }
    write_json(FINAL_RESULTS_PATH, bundle)
    return bundle
