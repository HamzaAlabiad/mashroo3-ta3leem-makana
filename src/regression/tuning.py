"""Leakage-safe hyperparameter searches for Milestone 2 ADR regression."""

from __future__ import annotations

import numpy as np
from sklearn.model_selection import GridSearchCV, GroupKFold, RandomizedSearchCV

from .modeling import (
    make_hist_gradient_boosting_pipeline,
    make_random_forest_pipeline,
    make_ridge_pipeline,
)


RANDOM_STATE = 42
CV_SPLITS = 3
SEARCH_N_JOBS = 2
SCORING = "neg_mean_absolute_error"

SEARCH_SPACES = {
    "ridge": {
        "regressor__alpha": [0.01, 0.1, 1.0, 10.0, 100.0, 1000.0],
    },
    "random_forest": {
        "regressor__n_estimators": [100, 160, 240],
        "regressor__max_depth": [None, 12, 20, 30],
        "regressor__min_samples_leaf": [1, 2, 4, 8],
        "regressor__max_features": ["sqrt", 0.5, 1.0],
        "regressor__max_samples": [None, 0.8],
    },
    "hist_gradient_boosting": {
        "regressor__learning_rate": [0.03, 0.05, 0.1],
        "regressor__max_iter": [100, 200, 300],
        "regressor__max_leaf_nodes": [15, 31, 63],
        "regressor__min_samples_leaf": [10, 20, 40],
        "regressor__l2_regularization": [0.0, 0.1, 1.0, 10.0],
    },
}

SEARCH_ITERATIONS = {
    "ridge": len(SEARCH_SPACES["ridge"]["regressor__alpha"]),
    "random_forest": 8,
    "hist_gradient_boosting": 8,
}


def make_group_cv() -> GroupKFold:
    """Return the fixed duplicate-group-aware cross-validation splitter."""
    return GroupKFold(n_splits=CV_SPLITS)


def group_fold_audit(groups) -> list[dict[str, int]]:
    """Summarize folds and fail if a duplicate group crosses train/validation."""
    group_values = np.asarray(groups)
    if group_values.ndim != 1 or group_values.size == 0:
        raise ValueError("Cross-validation groups must be a nonempty one-dimensional array.")
    rows = np.arange(group_values.size)
    summary = []
    for fold, (train_indices, validation_indices) in enumerate(
        make_group_cv().split(rows, groups=group_values),
        start=1,
    ):
        train_groups = set(group_values[train_indices].tolist())
        validation_groups = set(group_values[validation_indices].tolist())
        if train_groups.intersection(validation_groups):
            raise AssertionError("A duplicate group crosses a cross-validation fold.")
        summary.append({
            "fold": fold,
            "train_rows": int(len(train_indices)),
            "validation_rows": int(len(validation_indices)),
            "train_groups": int(len(train_groups)),
            "validation_groups": int(len(validation_groups)),
        })
    return summary


def make_search(model_name: str, preprocessor):
    """Build an unfitted, resource-bounded search for one approved model family."""
    common = {
        "scoring": SCORING,
        "cv": make_group_cv(),
        "refit": True,
        "return_train_score": False,
        "error_score": "raise",
    }
    if model_name == "ridge":
        return GridSearchCV(
            make_ridge_pipeline(preprocessor),
            SEARCH_SPACES[model_name],
            n_jobs=SEARCH_N_JOBS,
            **common,
        )
    if model_name == "random_forest":
        return RandomizedSearchCV(
            make_random_forest_pipeline(preprocessor, n_jobs=1),
            SEARCH_SPACES[model_name],
            n_iter=SEARCH_ITERATIONS[model_name],
            random_state=RANDOM_STATE,
            n_jobs=SEARCH_N_JOBS,
            **common,
        )
    if model_name == "hist_gradient_boosting":
        return RandomizedSearchCV(
            make_hist_gradient_boosting_pipeline(),
            SEARCH_SPACES[model_name],
            n_iter=SEARCH_ITERATIONS[model_name],
            random_state=RANDOM_STATE,
            n_jobs=SEARCH_N_JOBS,
            **common,
        )
    raise ValueError(f"Unsupported Milestone 2 model: {model_name}")

