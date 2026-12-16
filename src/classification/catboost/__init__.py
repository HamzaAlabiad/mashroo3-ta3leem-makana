"""Native category functions used by saved CatBoost pipelines."""

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

from src.preprocessing.features import CLASSIFICATION_CATEGORICAL_FEATURES
from src.preprocessing.policies import make_category_replacement_transformer

BASELINE_PARAMETERS = {"iterations": 400, "depth": 6, "learning_rate": 0.05}
TUNED_PARAMETERS = {
    "iterations": 600,
    "depth": 7,
    "learning_rate": 0.05,
    "class_weights": [1.06, 1.0],
}


def category_strings(frame):
    return frame.astype("string").fillna("NULL").replace("", "NULL")


def native_categories(frame):
    result = frame.copy()
    for name in result.select_dtypes(exclude="number"):
        result[name] = category_strings(result[[name]])[name].astype(object)
    return result


def make_classifier(parameters=None):
    from catboost import CatBoostClassifier

    settings = {**BASELINE_PARAMETERS, **(parameters or {})}
    return CatBoostClassifier(
        random_seed=42,
        thread_count=4,
        verbose=False,
        allow_writing_files=False,
        cat_features=CLASSIFICATION_CATEGORICAL_FEATURES,
        **settings,
    )


def make_pipeline(parameters=None):
    return Pipeline([
        ("category_rules", make_category_replacement_transformer()),
        ("strings", FunctionTransformer(native_categories)),
        ("classifier", make_classifier(parameters)),
    ])
