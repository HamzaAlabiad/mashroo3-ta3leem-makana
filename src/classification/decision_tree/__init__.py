SEARCH_SPACE = {"max_depth": [8, 16, None], "min_samples_leaf": [5, 20]}


def make_classifier():
    from .baseline import make_classifier as build_baseline

    return build_baseline()
