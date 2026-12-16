SEARCH_SPACE = {"max_depth": [16, None], "min_samples_leaf": [2, 8]}
TUNED_PARAMETERS = {"n_estimators": 160, "max_depth": None, "min_samples_leaf": 1, "max_features": 0.10}


def make_classifier():
    from .baseline import make_classifier as build_baseline

    return build_baseline()
