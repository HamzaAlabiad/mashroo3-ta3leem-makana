"""Compare two supervised ADR models with and without PCA."""

from __future__ import annotations

import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from src.preprocessing.datasets import load_supervised_data

from .constants import FEATURES, PREDICTION_POINT, TARGET
from .diagnostics import plot_model_comparison, write_csv, write_json
from .evaluation import regression_metrics
from .modeling import make_milestone2_pipeline, make_pca_pipeline
from .train_milestone2 import BASELINE_PARAMETERS, DISPLAY_NAMES


PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_ROOT = PROJECT_ROOT / "outputs" / "regression"
RESULTS_PATH = OUTPUT_ROOT / "milestone2_pca_results.json"
COMPARISON_PATH = OUTPUT_ROOT / "milestone2_pca_comparison.csv"
COMPARISON_PLOT_PATH = OUTPUT_ROOT / "milestone2_pca_comparison.png"
PCA_MODEL_NAMES = ("ridge", "random_forest")
VARIANCE_TO_KEEP = 0.95


def _fit_and_evaluate(model, x_train, y_train, x_validation, y_validation) -> dict:
    started = time.perf_counter()
    model.fit(x_train, y_train)
    fit_seconds = time.perf_counter() - started
    return {
        "fit_seconds": fit_seconds,
        "metrics": {
            "train": regression_metrics(y_train, model.predict(x_train)),
            "validation": regression_metrics(y_validation, model.predict(x_validation)),
        },
    }


def run_pca_experiments() -> dict:
    started = time.perf_counter()
    payload = load_supervised_data("regression")
    if any(key.endswith("_test") for key in payload):
        raise AssertionError("PCA experiments must not expose final-test data.")
    x_train = payload["X_train"]
    y_train = payload["y_train"]
    x_validation = payload["X_validation"]
    y_validation = payload["y_validation"]
    if tuple(x_train.columns) != FEATURES or tuple(x_validation.columns) != FEATURES:
        raise AssertionError("Regression feature order changed.")

    models = {}
    rows = []
    for model_name in PCA_MODEL_NAMES:
        parameters = BASELINE_PARAMETERS[model_name]
        original = make_milestone2_pipeline(
            model_name, payload["preprocessor"], parameters,
        )
        pca = make_pca_pipeline(
            model_name,
            payload["preprocessor"],
            parameters,
            variance_to_keep=VARIANCE_TO_KEEP,
        )
        original_result = _fit_and_evaluate(
            original, x_train, y_train, x_validation, y_validation,
        )
        pca_result = _fit_and_evaluate(
            pca, x_train, y_train, x_validation, y_validation,
        )
        pca_step = pca.named_steps["pca"]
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
            rows.append({
                "candidate": f"{DISPLAY_NAMES[model_name]} {representation}",
                "model": model_name,
                "variant": f"pca_{representation}",
                **result["metrics"]["validation"],
                "fit_seconds": result["fit_seconds"],
                "pca_components": result.get("components"),
                "explained_variance_ratio": result.get("explained_variance_ratio"),
            })

    comparison = pd.DataFrame(rows)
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
            "train_rows": int(len(x_train)),
            "validation_rows": int(len(x_validation)),
            "test_rows_accessed": 0,
        },
        "models": models,
        "comparison": rows,
    }
    write_json(RESULTS_PATH, bundle)
    return bundle

