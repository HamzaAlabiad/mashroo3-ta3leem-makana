"""Fresh preprocessing pipelines; task-row selection happens before fitting."""

from sklearn.pipeline import FeatureUnion, Pipeline

from .encoding import (
    make_classification_categorical_transformer,
    make_clustering_categorical_transformer,
    make_regression_categorical_transformer,
)
from .numeric import (
    make_classification_numeric_transformer,
    make_clustering_numeric_transformer,
    make_regression_numeric_transformer,
)
from .policies import make_category_replacement_transformer


def _combine(numeric_transformer, categorical_transformer):
    return Pipeline([
        ("category_rules", make_category_replacement_transformer()),
        ("features", FeatureUnion([
            ("numeric", numeric_transformer),
            ("categorical", categorical_transformer),
        ])),
    ])


def make_regression_preprocessor():
    return _combine(
        make_regression_numeric_transformer(),
        make_regression_categorical_transformer(),
    )


def make_classification_preprocessor():
    return _combine(
        make_classification_numeric_transformer(),
        make_classification_categorical_transformer(),
    )


def make_clustering_preprocessor(numeric_features=None):
    """The caller must select eligible analysis records before using this tool."""
    return _combine(
        make_clustering_numeric_transformer(numeric_features),
        make_clustering_categorical_transformer(),
    )


def make_segmentation_preprocessor(numeric_features, categorical_features):
    """Use the experiment's ordered columns after the shared category replacements."""
    from sklearn.compose import ColumnTransformer
    from sklearn.preprocessing import OneHotEncoder, StandardScaler

    return ColumnTransformer([
        ("numeric", StandardScaler(), numeric_features),
        ("categorical", OneHotEncoder(handle_unknown="ignore"), categorical_features),
    ])
