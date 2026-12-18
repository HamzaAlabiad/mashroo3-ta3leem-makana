"""Compare two supervised ADR models with and without PCA."""

from __future__ import annotations

import time
from datetime import datetime, timezone

import pandas as pd

from src.preprocessing.datasets import load_supervised_data

from .constants import (
    BASELINE_PARAMETERS,
    DISPLAY_NAMES,
    FEATURES,
    MILESTONE2_OUTPUT_ROOT as OUTPUT_ROOT,
    MILESTONE2_PCA_RESULTS_PATH as RESULTS_PATH,
    PREDICTION_POINT,
    PROJECT_ROOT,
    TARGET,
)
from .diagnostics import plot_model_comparison, write_csv, write_json
from .evaluation import regression_metrics
from .modeling import make_milestone2_pipeline, make_pca_pipeline


COMPARISON_PATH = OUTPUT_ROOT / "milestone2_pca_comparison.csv"
COMPARISON_PLOT_PATH = OUTPUT_ROOT / "milestone2_pca_comparison.png"
PCA_MODEL_NAMES = ("ridge", "random_forest")
VARIANCE_TO_KEEP = 0.95


def _fit_and_evaluate(
    model, training_features, training_adr, validation_features, validation_adr,
) -> dict:
    started = time.perf_counter()
    model.fit(training_features, training_adr)
    fit_seconds = time.perf_counter() - started
    return {
        "fit_seconds": fit_seconds,
        "metrics": {
            "train": regression_metrics(training_adr, model.predict(training_features)),
            "validation": regression_metrics(
                validation_adr, model.predict(validation_features),
            ),
        },
    }


def run_pca_experiments() -> dict:
    started = time.perf_counter()
    development = load_supervised_data("regression")
    if any(key.endswith("_test") for key in development):
        raise AssertionError("PCA experiments must not expose final-test data.")
    training_features = development["X_train"]
    training_adr = development["y_train"]
    validation_features = development["X_validation"]
    validation_adr = development["y_validation"]
    if tuple(training_features.columns) != FEATURES or tuple(validation_features.columns) != FEATURES:
        raise AssertionError("Regression feature order changed.")

    models = {}
    comparison_rows = []
    for model_name in PCA_MODEL_NAMES:
        parameters = BASELINE_PARAMETERS[model_name]
        original_pipeline = make_milestone2_pipeline(
            model_name, development["preprocessor"], parameters,
        )
        pca_pipeline = make_pca_pipeline(
            model_name,
            development["preprocessor"],
            parameters,
            variance_to_keep=VARIANCE_TO_KEEP,
        )
        original_result = _fit_and_evaluate(
            original_pipeline, training_features, training_adr, validation_features, validation_adr,
        )
        pca_result = _fit_and_evaluate(
            pca_pipeline, training_features, training_adr, validation_features, validation_adr,
        )
        pca_step = pca_pipeline.named_steps["pca"]
        pca_result["components"] = int(pca_step.n_components_)
        pca_result["explained_variance_ratio"] = float(
            pca_step.explained_variance_ratio_.sum(),
        )
        models[model_name] = {
            "display_name": DISPLAY_NAMES[model_name],
            "parameters": parameters,
            "original": original_result,
            "pca": pca_result,
        }
        for representation, result in [
            ("original", original_result),
            ("pca", pca_result),
        ]:
            comparison_rows.append({
                "candidate": f"{DISPLAY_NAMES[model_name]} {representation}",
                "model": model_name,
                "variant": representation,
                **result["metrics"]["validation"],
                "fit_seconds": result["fit_seconds"],
                "pca_components": result.get("components"),
                "explained_variance_ratio": result.get("explained_variance_ratio"),
            })

    comparison = pd.DataFrame(comparison_rows)
    write_csv(COMPARISON_PATH, comparison)
    plot_model_comparison(comparison, COMPARISON_PLOT_PATH)
    bundle = {
        "experiment": {
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "prediction_point": PREDICTION_POINT,
            "target": TARGET,
            "variance_to_keep": VARIANCE_TO_KEEP,
            "final_test_evaluated": False,
            "elapsed_seconds": time.perf_counter() - started,
        },
        "data": {
            "train_rows": int(len(training_features)),
            "validation_rows": int(len(validation_features)),
            "test_rows_accessed": 0,
        },
        "models": models,
        "comparison": comparison_rows,
    }
    write_json(RESULTS_PATH, bundle)
    return bundle
