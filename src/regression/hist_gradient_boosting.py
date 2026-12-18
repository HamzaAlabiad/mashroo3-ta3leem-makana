"""Dense categorical preprocessing for HistGradientBoosting."""

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import OrdinalEncoder

from src.preprocessing.numeric import make_regression_numeric_transformer
from src.preprocessing.policies import make_category_replacement_transformer

from .constants import CATEGORICAL_FEATURES


def make_hist_gradient_boosting_preprocessor() -> Pipeline:
    """Apply the shared policies and encode each nominal field in one column."""
    encoder = OrdinalEncoder(
        handle_unknown="use_encoded_value",
        unknown_value=-1,
        dtype=float,
    )
    categorical_transformer = ColumnTransformer(
        [("categorical", encoder, list(CATEGORICAL_FEATURES))],
        remainder="drop",
    )
    features = FeatureUnion([
        ("numeric", make_regression_numeric_transformer()),
        ("categorical", categorical_transformer),
    ])
    return Pipeline([
        ("category_rules", make_category_replacement_transformer()),
        ("features", features),
    ])
