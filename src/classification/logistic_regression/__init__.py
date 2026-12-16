SEARCH_SPACE = {"C": [0.1, 1.0, 10.0]}


def make_classifier():
    from .baseline import make_classifier as build_baseline

    return build_baseline()
