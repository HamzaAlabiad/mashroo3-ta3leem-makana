"""Model factories for the Milestone 1 baseline and Milestone 2 experiments."""

from __future__ import annotations

from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.decomposition import PCA
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import FunctionTransformer, OrdinalEncoder, StandardScaler
from scipy import sparse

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


def make_ridge_pipeline(preprocessor, *, alpha: float = 1.0, solver: str = "lsqr") -> Pipeline:
    """Create a sparse-compatible Ridge pipeline with explicit parameters."""
    return Pipeline([
        ("preprocessor", clone(preprocessor)),
        ("feature_scaler", StandardScaler(with_mean=False)),
        ("regressor", Ridge(alpha=alpha, solver=solver)),
    ])


def make_random_forest_pipeline(
    preprocessor,
    *,
    n_estimators: int = 100,
    max_depth: int | None = None,
    min_samples_leaf: int = 1,
    max_features: float | str = 1.0,
    max_samples: float | None = None,
    n_jobs: int | None = -1,
) -> Pipeline:
    """Create a sparse-compatible Random Forest pipeline."""
    return Pipeline([
        ("preprocessor", clone(preprocessor)),
        (
            "regressor",
            RandomForestRegressor(
                n_estimators=n_estimators,
                max_depth=max_depth,
                min_samples_leaf=min_samples_leaf,
                max_features=max_features,
                max_samples=max_samples,
                random_state=42,
                n_jobs=n_jobs,
            ),
        ),
    ])


def make_milestone2_pipeline(
    model_name: str,
    preprocessor,
    parameters: dict | None = None,
    *,
    n_jobs: int | None = -1,
) -> Pipeline:
    """Rebuild one approved Milestone 2 candidate from recorded parameters."""
    values = dict(parameters or {})
    if model_name == "ridge":
        return make_ridge_pipeline(preprocessor, **values)
    if model_name == "random_forest":
        values.setdefault("n_jobs", n_jobs)
        return make_random_forest_pipeline(preprocessor, **values)
    if model_name == "hist_gradient_boosting":
        return make_hist_gradient_boosting_pipeline(**values)
    raise ValueError(f"Unsupported Milestone 2 model: {model_name}")


def _sparse_to_dense(values):
    return values.toarray() if sparse.issparse(values) else values


def make_pca_pipeline(
    model_name: str,
    preprocessor,
    parameters: dict | None = None,
    *,
    variance_to_keep: float = 0.95,
    n_jobs: int | None = -1,
) -> Pipeline:
    """Build a training-fitted PCA comparison for Ridge or Random Forest."""
    if model_name not in {"ridge", "random_forest"}:
        raise ValueError("PCA comparison supports Ridge and Random Forest only.")
    if not 0 < variance_to_keep < 1:
        raise ValueError("PCA retained variance must be between zero and one.")
    base = make_milestone2_pipeline(model_name, preprocessor, parameters, n_jobs=n_jobs)
    return Pipeline([
        ("preprocessor", clone(preprocessor)),
        ("feature_scaler", StandardScaler(with_mean=False)),
        (
            "to_dense",
            FunctionTransformer(
                _sparse_to_dense,
                accept_sparse=True,
                feature_names_out="one-to-one",
            ),
        ),
        (
            "pca",
            PCA(n_components=variance_to_keep, svd_solver="covariance_eigh"),
        ),
        ("regressor", base.named_steps["regressor"]),
    ])


def make_hist_gradient_boosting_pipeline(
    *,
    learning_rate: float = 0.1,
    max_iter: int = 100,
    max_leaf_nodes: int = 31,
    min_samples_leaf: int = 20,
    l2_regularization: float = 0.0,
) -> Pipeline:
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
                learning_rate=learning_rate,
                max_iter=max_iter,
                max_leaf_nodes=max_leaf_nodes,
                min_samples_leaf=min_samples_leaf,
                l2_regularization=l2_regularization,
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
