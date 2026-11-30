"""Freeze the selected ADR model and perform the single final-test evaluation."""

from __future__ import annotations

import json
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from src.preprocessing.datasets import load_supervised_data, load_supervised_test_data

from .artifact import (
    file_sha256,
    load_regression_artifact,
    predict_frame,
    save_regression_artifact,
)
from .constants import FEATURES, PREDICTION_POINT, TARGET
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
from .modeling import make_milestone2_pipeline, make_pca_pipeline
from .train_milestone2 import BASELINE_PARAMETERS


PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_ROOT = PROJECT_ROOT / "outputs" / "regression"
VALIDATION_RESULTS_PATH = OUTPUT_ROOT / "milestone2_validation_results.json"
PCA_RESULTS_PATH = OUTPUT_ROOT / "milestone2_pca_results.json"
FINAL_RESULTS_PATH = OUTPUT_ROOT / "milestone2_final_results.json"
ARTIFACT_PATH = PROJECT_ROOT / "outputs" / "artifacts" / "milestone2_final_pipeline.joblib"
EXAMPLE_PATH = PROJECT_ROOT / "outputs" / "artifacts" / "milestone2_inference_example.json"
PREDICTIONS_PATH = PROJECT_ROOT / "outputs" / "diagnostics" / "milestone2_final_test_predictions.csv"
MODEL_LABELS = {
    "ridge": "Ridge",
    "random_forest": "Random Forest",
    "hist_gradient_boosting": "HistGradientBoosting",
}


def _read_json(path: Path) -> dict:
    with path.open(encoding="utf-8") as stream:
        return json.load(stream)


def _current_revision() -> str:
    completed = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=PROJECT_ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    return completed.stdout.strip()


def _freeze_selection(validation: dict, pca: dict) -> dict:
    if validation["experiment"]["final_test_evaluated"] or pca["experiment"]["final_test_evaluated"]:
        raise AssertionError("Selection evidence must not contain final-test results.")
    selected = dict(validation["selection"])
    candidates = []
    for row in pca["comparison"]:
        if row["variant"] == "pca":
            candidates.append(row)
    if candidates:
        best_pca = min(candidates, key=lambda row: (row["mae"], row["rmse"], -row["r2"]))
        current = selected["validation_metrics"]
        if (best_pca["mae"], best_pca["rmse"], -best_pca["r2"]) < (
            current["mae"], current["rmse"], -current["r2"],
        ):
            selected = {
                "criterion": "lowest validation MAE across tuned/baseline and PCA candidates",
                "model": best_pca["model"],
                "variant": "pca",
                "parameters": BASELINE_PARAMETERS[best_pca["model"]],
                "validation_metrics": {
                    metric: best_pca[metric] for metric in ["mae", "mse", "rmse", "r2"]
                },
            }
    selected["frozen_before_test"] = True
    return selected


def _build_selected_model(selection: dict, preprocessor):
    if selection["variant"] == "pca":
        return make_pca_pipeline(
            selection["model"], preprocessor, selection["parameters"],
        )
    return make_milestone2_pipeline(
        selection["model"], preprocessor, selection["parameters"],
    )


def run_final_evaluation(*, confirm_final_test: bool = False) -> dict:
    if not confirm_final_test:
        raise ValueError("Final-test evaluation requires explicit confirmation.")
    if FINAL_RESULTS_PATH.exists():
        raise FileExistsError(
            "Final-test results already exist; repeated evaluation is intentionally blocked."
        )
    validation = _read_json(VALIDATION_RESULTS_PATH)
    pca = _read_json(PCA_RESULTS_PATH)
    selection = _freeze_selection(validation, pca)
    revision = _current_revision()

    development = load_supervised_data("regression")
    final = load_supervised_test_data("regression")
    x_development = pd.concat(
        [development["X_train"], development["X_validation"]], axis=0,
    )
    y_development = pd.concat(
        [development["y_train"], development["y_validation"]], axis=0,
    )
    development_groups = set(development["groups_train"]) | set(
        development["groups_validation"]
    )
    if development_groups.intersection(set(final["groups_test"])):
        raise AssertionError("A duplicate group crosses development and final test.")
    if tuple(x_development.columns) != FEATURES or tuple(final["X_test"].columns) != FEATURES:
        raise AssertionError("Final-evaluation feature schema changed.")

    model = _build_selected_model(selection, development["preprocessor"])
    fit_started = time.perf_counter()
    model.fit(x_development, y_development)
    fit_seconds = time.perf_counter() - fit_started
    model_label = f"Milestone 2 final {MODEL_LABELS[selection['model']]}"
    metadata = {
        "selection": selection,
        "development_rows": int(len(x_development)),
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

    development_predictions = np.asarray(model.predict(x_development), dtype=float)
    test_predictions = np.asarray(model.predict(final["X_test"]), dtype=float)
    development_metrics = regression_metrics(y_development, development_predictions)
    test_metrics = regression_metrics(final["y_test"], test_predictions)
    test_table = prediction_table(
        final["X_test"].index,
        final["y_test"],
        test_predictions,
        np.zeros(len(final["X_test"]), dtype=int),
    ).drop(columns="is_canceled")
    write_csv(PREDICTIONS_PATH, test_table)
    plot_predicted_vs_actual(
        final["y_test"], test_predictions, "final test",
        OUTPUT_ROOT / "milestone2_final_predicted_vs_actual.png",
        model_label=MODEL_LABELS[selection["model"]],
    )
    plot_residuals(
        final["y_test"], test_predictions, "final test",
        OUTPUT_ROOT / "milestone2_final_residuals.png",
        model_label=MODEL_LABELS[selection["model"]],
    )
    plot_residual_distribution(
        final["y_test"],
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
            "development_rows": int(len(x_development)),
            "test_rows": int(len(final["X_test"])),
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

