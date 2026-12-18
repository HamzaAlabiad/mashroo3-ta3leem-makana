"""Numerical preparation for the three Milestone 1 baselines."""

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.utils.validation import check_array

from .data_policies import NUMERIC_MISSING_STRATEGIES
from .features import (
    CLASSIFICATION_NUMERIC_FEATURES,
    CLUSTERING_NUMERIC_FEATURES,
    REGRESSION_NUMERIC_FEATURES,
)


def _require_numeric_values(data, column, allow_missing):
    return check_array(
        data,
        dtype=float,
        ensure_all_finite="allow-nan" if allow_missing else True,
        input_name=column,
    )


def _training_median(values):
    # Called by the imputer during fit, not when transforming later bookings.
    if values.size == 0:
        raise ValueError("Cannot learn the Children median: training values are all missing.")
    return np.median(values)


def _make_numeric_transformer(columns, scale, impute_children):
    transformers = []
    for column in columns:
        fill_missing = impute_children and column == "Children"
        steps = [
            (
                "validate",
                FunctionTransformer(
                    _require_numeric_values,
                    kw_args={"column": column, "allow_missing": fill_missing},
                    feature_names_out="one-to-one",
                ),
            ),
        ]
        if fill_missing:
            if NUMERIC_MISSING_STRATEGIES[column] != "median":
                raise ValueError("Only the agreed Children median strategy is supported.")
            steps.append(("impute", SimpleImputer(strategy=_training_median)))
        if scale:
            steps.append(("scale", StandardScaler()))
        transformers.append((column, Pipeline(steps), [column]))

    # One branch per column preserves the declared feature order.
    return ColumnTransformer(
        transformers=transformers,
        remainder="drop",
        verbose_feature_names_out=False,
    )


def make_regression_numeric_transformer():
    """Return fresh preparation that imputes Children and keeps original units."""
    return _make_numeric_transformer(
        REGRESSION_NUMERIC_FEATURES, scale=False, impute_children=True,
    )


def make_classification_numeric_transformer():
    """Return fresh preparation that imputes Children, then standardizes inputs."""
    return _make_numeric_transformer(
        CLASSIFICATION_NUMERIC_FEATURES, scale=True, impute_children=True,
    )


def make_clustering_numeric_transformer(features=None):
    """Return fresh scaling for records already admitted by clustering eligibility."""
    return _make_numeric_transformer(
        CLUSTERING_NUMERIC_FEATURES if features is None else features,
        scale=True, impute_children=False,
    )
