"""Run Milestone 2 baseline and tuned ADR validation experiments."""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from sklearn.utils.validation import check_is_fitted

from src.preprocessing.datasets import load_supervised_data

from .artifact import read_json
from .constants import (
    BASELINE_PARAMETERS,
    DISPLAY_NAMES,
    FEATURES,
    MILESTONE2_OUTPUT_ROOT as OUTPUT_ROOT,
    MILESTONE2_VALIDATION_RESULTS_PATH as RESULTS_PATH,
    MODEL_NAMES,
    PREDICTION_POINT,
    PROJECT_ROOT,
    TARGET,
)
from .diagnostics import plot_model_comparison, write_csv, write_json
from .evaluation import regression_metrics
from .model_selection import select_validation_candidate as _select_candidate
from .modeling import make_milestone2_pipeline
from .tuning import (
    CV_SPLITS,
    SCORING,
    SEARCH_ITERATIONS,
    SEARCH_SPACES,
    group_fold_audit,
    make_search,
)


COMPARISON_PATH = OUTPUT_ROOT / "milestone2_model_comparison.csv"
COMPARISON_PLOT_PATH = OUTPUT_ROOT / "milestone2_model_comparison.png"
MILESTONE1_RESULTS_PATH = PROJECT_ROOT / "outputs" / "metrics" / "milestone1_metrics.json"

def _strip_search_prefix(parameters: dict) -> dict:
    prefix = "regressor__"
    model_parameters = {}
    for name, value in parameters.items():
        if name.startswith(prefix):
            name = name[len(prefix):]
        model_parameters[name] = value
    return model_parameters


def _evaluate(model, training_features, training_adr, validation_features, validation_adr) -> dict:
    check_is_fitted(model)
    training_predictions = np.asarray(model.predict(training_features), dtype=float)
    validation_predictions = np.asarray(model.predict(validation_features), dtype=float)
    return {
        "train": regression_metrics(training_adr, training_predictions),
        "validation": regression_metrics(validation_adr, validation_predictions),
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


def _compare_model_on_validation(model_name: str, development: dict) -> dict:
    training_features = development["X_train"]
    training_adr = development["y_train"]
    validation_features = development["X_validation"]
    validation_adr = development["y_validation"]
    preprocessor = development["preprocessor"]
    baseline_parameters = BASELINE_PARAMETERS[model_name]

    baseline = make_milestone2_pipeline(model_name, preprocessor, baseline_parameters)
    baseline_started = time.perf_counter()
    baseline.fit(training_features, training_adr)
    baseline_seconds = time.perf_counter() - baseline_started
    baseline_metrics = _evaluate(
        baseline, training_features, training_adr, validation_features, validation_adr,
    )

    search = make_search(model_name, preprocessor)
    search_started = time.perf_counter()
    search.fit(training_features, training_adr, groups=development["groups_train"])
    search_seconds = time.perf_counter() - search_started
    tuned_metrics = _evaluate(
        search.best_estimator_,
        training_features,
        training_adr,
        validation_features,
        validation_adr,
    )
    best_parameters = _strip_search_prefix(search.best_params_)
    return {
        "display_name": DISPLAY_NAMES[model_name],
        "baseline": {
            "parameters": baseline_parameters,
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


def _load_ols_reference() -> dict:
    payload = read_json(MILESTONE1_RESULTS_PATH)
    if payload["experiment"]["final_test_evaluated"]:
        raise AssertionError("Milestone 1 results unexpectedly include final-test evaluation.")
    return payload["metrics"]["ols"]


def run_validation_experiments() -> dict:
    started = time.perf_counter()
    development = load_supervised_data("regression")
    if any(key.endswith("_test") for key in development):
        raise AssertionError("Validation experiments must not expose final-test data.")
    training_features = development["X_train"]
    validation_features = development["X_validation"]
    training_groups = development["groups_train"]
    if tuple(training_features.columns) != FEATURES or tuple(validation_features.columns) != FEATURES:
        raise AssertionError("Regression feature order changed.")
    if set(training_groups).intersection(set(development["groups_validation"])):
        raise AssertionError("Duplicate groups cross train and validation.")

    fold_audit = group_fold_audit(training_groups)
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
        family_results = _compare_model_on_validation(model_name, development)
        models[model_name] = family_results
        for variant in ("baseline", "tuned"):
            result = family_results[variant]
            comparison_rows.append({
                "candidate": f"{DISPLAY_NAMES[model_name]} {variant}",
                "model": model_name,
                "variant": variant,
                **result["metrics"]["validation"],
                "fit_seconds": result.get("fit_seconds", result.get("refit_seconds")),
                "search_seconds": result.get("search_seconds"),
                "cv_best_mae": result.get("cv_best_mae"),
                "parameters": result.get("parameters", result.get("best_parameters")),
            })

    selection_rows = [row for row in comparison_rows if row["model"] != "ols"]
    selection = _select_candidate(selection_rows)
    comparison = pd.DataFrame(comparison_rows)
    csv_table = comparison.copy()
    csv_table["parameters"] = [
        json.dumps(parameters, sort_keys=True) for parameters in csv_table["parameters"]
    ]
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
            "train_rows": int(len(training_features)),
            "validation_rows": int(len(validation_features)),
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
