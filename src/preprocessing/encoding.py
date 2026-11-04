"""Categorical-only transformers; numerical preparation is added separately."""

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder

from .features import (
    CLASSIFICATION_CATEGORICAL_FEATURES,
    CLUSTERING_CATEGORICAL_FEATURES,
    REGRESSION_CATEGORICAL_FEATURES,
)


def make_regression_categorical_transformer():
    """Create fresh, unfitted categorical preparation for OLS."""
    encoder = OneHotEncoder(
        drop="first",
        handle_unknown="ignore",
        sparse_output=True,
    )
    return ColumnTransformer(
        transformers=[
            ("categorical", encoder, REGRESSION_CATEGORICAL_FEATURES.copy()),
        ],
        remainder="drop",
    )


def make_classification_categorical_transformer():
    """Create fresh, unfitted categorical preparation for logistic regression."""
    encoder = OneHotEncoder(
        drop=None,
        handle_unknown="ignore",
        sparse_output=True,
    )
    return ColumnTransformer(
        transformers=[
            ("categorical", encoder, CLASSIFICATION_CATEGORICAL_FEATURES.copy()),
        ],
        remainder="drop",
    )


def make_clustering_categorical_transformer():
    """Create fresh, unfitted categorical preparation for K-Means."""
    encoder = OneHotEncoder(
        drop=None,
        handle_unknown="ignore",
        sparse_output=True,
    )
    return ColumnTransformer(
        transformers=[
            ("categorical", encoder, CLUSTERING_CATEGORICAL_FEATURES.copy()),
        ],
        remainder="drop",
    )
