"""Run Milestone 2 baseline and tuned ADR validation experiments."""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.utils.validation import check_is_fitted

from src.preprocessing.datasets import load_supervised_data

from .constants import FEATURES, PREDICTION_POINT, TARGET
from .diagnostics import plot_model_comparison, write_csv, write_json
from .evaluation import regression_metrics
from .modeling import make_milestone2_pipeline
from .tuning import (
    CV_SPLITS,
    SCORING,
    SEARCH_ITERATIONS,
    SEARCH_SPACES,
    group_fold_audit,
    make_search,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_ROOT = PROJECT_ROOT / "outputs" / "regression"
RESULTS_PATH = OUTPUT_ROOT / "milestone2_validation_results.json"
COMPARISON_PATH = OUTPUT_ROOT / "milestone2_model_comparison.csv"
COMPARISON_PLOT_PATH = OUTPUT_ROOT / "milestone2_model_comparison.png"
MILESTONE1_RESULTS_PATH = PROJECT_ROOT / "outputs" / "metrics" / "milestone1_metrics.json"

MODEL_NAMES = ("ridge", "random_forest", "hist_gradient_boosting")
DISPLAY_NAMES = {
    "ols": "OLS reference",
    "ridge": "Ridge",
    "random_forest": "Random Forest",
    "hist_gradient_boosting": "HistGradientBoosting",
}
BASELINE_PARAMETERS = {
    "ridge": {"alpha": 1.0, "solver": "lsqr"},
    "random_forest": {
        "n_estimators": 100,
        "max_depth": None,
        "min_samples_leaf": 1,
        "max_features": 1.0,
        "max_samples": None,
    },
    "hist_gradient_boosting": {
        "learning_rate": 0.1,
        "max_iter": 100,
        "max_leaf_nodes": 31,
        "min_samples_leaf": 20,
        "l2_regularization": 0.0,
    },
}


def _strip_search_prefix(parameters: dict) -> dict:
    prefix = "regressor__"
    output = {}
    for name, value in parameters.items():
        output[name[len(prefix):] if name.startswith(prefix) else name] = value
    return output


def _evaluate(model, x_train, y_train, x_validation, y_validation) -> dict:
    check_is_fitted(model)
    train_predictions = np.asarray(model.predict(x_train), dtype=float)
    validation_predictions = np.asarray(model.predict(x_validation), dtype=float)
    return {
        "train": regression_metrics(y_train, train_predictions),
        "validation": regression_metrics(y_validation, validation_predictions),
    }


def _cv_candidates(search) -> list[dict]:
    rows = []
    results = search.cv_results_
    for index in np.argsort(results["rank_test_score"]):
        rows.append({
            "rank": int(results["rank_test_score"][index]),
            "mean_cv_mae": float(-results["mean_test_score"][index]),
            "std_cv_score": float(results["std_test_score"][index]),
            "mean_fit_seconds": float(results["mean_fit_time"][index]),
            "parameters": _strip_search_prefix(results["params"][index]),
        })
    return rows


def _select_candidate(rows: list[dict]) -> dict:
    if not rows:
        raise ValueError("At least one validation candidate is required.")
    required = {"model", "variant", "mae", "rmse", "r2", "parameters"}
    if any(not required.issubset(row) for row in rows):
        raise ValueError("A validation candidate is incomplete.")
    selected = min(rows, key=lambda row: (row["mae"], row["rmse"], -row["r2"]))
    return {
        "criterion": "lowest validation MAE; RMSE then R² break exact ties",
        "model": selected["model"],
        "variant": selected["variant"],
        "parameters": selected["parameters"],
        "validation_metrics": {
            metric: selected[metric] for metric in ["mae", "mse", "rmse", "r2"]
        },
    }


def _load_ols_reference() -> dict:
    with MILESTONE1_RESULTS_PATH.open(encoding="utf-8") as stream:
        payload = json.load(stream)
    if payload["experiment"]["final_test_evaluated"]:
        raise AssertionError("Milestone 1 results unexpectedly include final-test evaluation.")
    return payload["metrics"]["ols"]


def run_validation_experiments() -> dict:
    started = time.perf_counter()
    payload = load_supervised_data("regression")
    if any(key.endswith("_test") for key in payload):
        raise AssertionError("Validation experiments must not expose final-test data.")
    x_train = payload["X_train"]
    y_train = payload["y_train"]
    x_validation = payload["X_validation"]
    y_validation = payload["y_validation"]
    groups = payload["groups_train"]
    if tuple(x_train.columns) != FEATURES or tuple(x_validation.columns) != FEATURES:
        raise AssertionError("Regression feature order changed.")
    if set(groups).intersection(set(payload["groups_validation"])):
        raise AssertionError("Duplicate groups cross train and validation.")

    fold_audit = group_fold_audit(groups)
    models = {}
    comparison_rows = []
    ols = _load_ols_reference()
    comparison_rows.append({
        "candidate": DISPLAY_NAMES["ols"],
        "model": "ols",
        "variant": "milestone1_reference",
        **ols["validation"],
        "fit_seconds": None,
        "search_seconds": None,
        "cv_best_mae": None,
        "parameters": {},
    })

    for model_name in MODEL_NAMES:
        baseline = make_milestone2_pipeline(
            model_name,
            payload["preprocessor"],
            BASELINE_PARAMETERS[model_name],
        )
        baseline_started = time.perf_counter()
        baseline.fit(x_train, y_train)
        baseline_seconds = time.perf_counter() - baseline_started
        baseline_metrics = _evaluate(baseline, x_train, y_train, x_validation, y_validation)

        search = make_search(model_name, payload["preprocessor"])
        search_started = time.perf_counter()
        search.fit(x_train, y_train, groups=groups)
        search_seconds = time.perf_counter() - search_started
        tuned_metrics = _evaluate(
            search.best_estimator_, x_train, y_train, x_validation, y_validation,
        )
        best_parameters = _strip_search_prefix(search.best_params_)
        models[model_name] = {
            "display_name": DISPLAY_NAMES[model_name],
            "baseline": {
                "parameters": BASELINE_PARAMETERS[model_name],
                "fit_seconds": baseline_seconds,
                "metrics": baseline_metrics,
            },
            "tuned": {
                "search_method": type(search).__name__,
                "search_space": SEARCH_SPACES[model_name],
                "candidate_count": SEARCH_ITERATIONS[model_name],
                "cv_best_mae": float(-search.best_score_),
                "best_parameters": best_parameters,
                "search_seconds": search_seconds,
                "refit_seconds": float(search.refit_time_),
                "cv_candidates": _cv_candidates(search),
                "metrics": tuned_metrics,
            },
        }
        for variant, result in [
            ("baseline", models[model_name]["baseline"]),
            ("tuned", models[model_name]["tuned"]),
        ]:
            validation = result["metrics"]["validation"]
            comparison_rows.append({
                "candidate": f"{DISPLAY_NAMES[model_name]} {variant}",
                "model": model_name,
                "variant": variant,
                **validation,
                "fit_seconds": result.get("fit_seconds", result.get("refit_seconds")),
                "search_seconds": result.get("search_seconds"),
                "cv_best_mae": result.get("cv_best_mae"),
                "parameters": result.get("parameters", result.get("best_parameters")),
            })

    selection_rows = [row for row in comparison_rows if row["model"] != "ols"]
    selection = _select_candidate(selection_rows)
    comparison = pd.DataFrame(comparison_rows)
    csv_table = comparison.copy()
    csv_table["parameters"] = csv_table["parameters"].map(
        lambda value: json.dumps(value, sort_keys=True),
    )
    write_csv(COMPARISON_PATH, csv_table)
    plot_model_comparison(comparison, COMPARISON_PLOT_PATH)

    bundle = {
        "experiment": {
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "prediction_point": PREDICTION_POINT,
            "target": TARGET,
            "final_test_evaluated": False,
            "elapsed_seconds": time.perf_counter() - started,
        },
        "data": {
            "raw_feature_count": len(FEATURES),
            "train_rows": int(len(x_train)),
            "validation_rows": int(len(x_validation)),
            "test_rows_accessed": 0,
            "cross_partition_duplicate_groups": 0,
        },
        "cross_validation": {
            "splitter": "GroupKFold",
            "splits": CV_SPLITS,
            "groups": "DuplicateGroup",
            "scoring": SCORING,
            "fold_audit": fold_audit,
        },
        "ols_reference": ols,
        "models": models,
        "comparison": comparison_rows,
        "selection": selection,
    }
    write_json(RESULTS_PATH, bundle)
    return bundle

