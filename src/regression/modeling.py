"""Model factories for the Milestone 1 baseline and future compatibility."""

from __future__ import annotations

from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import OrdinalEncoder

from src.preprocessing.numeric import make_regression_numeric_transformer
from src.preprocessing.policies import make_category_replacement_transformer

from .constants import CATEGORICAL_FEATURES, NUMERIC_FEATURES


def make_ols_pipeline(preprocessor) -> Pipeline:
    """Create a fresh end-to-end Ordinary Least Squares pipeline."""
    return Pipeline([
        ("preprocessor", clone(preprocessor)),
        ("regressor", LinearRegression()),
    ])


def make_dummy_pipeline(preprocessor, strategy: str) -> Pipeline:
    if strategy not in {"mean", "median"}:
        raise ValueError("Dummy strategy must be 'mean' or 'median'.")
    return Pipeline([
        ("preprocessor", clone(preprocessor)),
        ("regressor", DummyRegressor(strategy=strategy)),
    ])


def make_ridge_pipeline(preprocessor) -> Pipeline:
    """Sparse-compatible Milestone 2 Ridge baseline factory."""
    return Pipeline([
        ("preprocessor", clone(preprocessor)),
        ("regressor", Ridge(alpha=1.0, solver="lsqr")),
    ])


def make_random_forest_pipeline(preprocessor) -> Pipeline:
    """Sparse-compatible Milestone 2 Random Forest baseline factory."""
    return Pipeline([
        ("preprocessor", clone(preprocessor)),
        (
            "regressor",
            RandomForestRegressor(
                n_estimators=100,
                random_state=42,
                n_jobs=-1,
            ),
        ),
    ])


def make_hist_gradient_boosting_pipeline() -> Pipeline:
    """Dense/native-categorical Milestone 2 factory.

    HistGradientBoosting does not consume the team's sparse one-hot output.
    This alternative retains the category-replacement and Children-imputation
    policies while ordinal-encoding nominal categories and declaring them as
    categorical to the estimator.
    """
    encoder = OrdinalEncoder(
        handle_unknown="use_encoded_value",
        unknown_value=-1,
        dtype=float,
    )
    categorical = ColumnTransformer(
        [("categorical", encoder, list(CATEGORICAL_FEATURES))],
        remainder="drop",
    )
    preprocessor = Pipeline([
        ("category_rules", make_category_replacement_transformer()),
        (
            "features",
            FeatureUnion([
                ("numeric", make_regression_numeric_transformer()),
                ("categorical", categorical),
            ]),
        ),
    ])
    categorical_mask = [False] * len(NUMERIC_FEATURES) + [True] * len(CATEGORICAL_FEATURES)
    return Pipeline([
        ("preprocessor", preprocessor),
        (
            "regressor",
            HistGradientBoostingRegressor(
                categorical_features=categorical_mask,
                random_state=42,
            ),
        ),
    ])


def future_model_factories(preprocessor) -> dict[str, callable]:
    """Return non-fitted factories; this function performs no H2 experiments."""
    return {
        "ridge": lambda: make_ridge_pipeline(preprocessor),
        "random_forest": lambda: make_random_forest_pipeline(preprocessor),
        "hist_gradient_boosting": make_hist_gradient_boosting_pipeline,
    }
