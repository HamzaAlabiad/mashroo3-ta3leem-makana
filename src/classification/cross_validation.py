from time import perf_counter

from sklearn.model_selection import StratifiedGroupKFold, cross_validate

from src.classification.evaluation import SCORING, cv_summary


def make_folds(data):
    X_train = data["X_train"]
    y_train = data["y_train"]
    groups = data["groups_train"]
    if not X_train.index.equals(y_train.index) or not X_train.index.equals(groups.index):
        raise ValueError("Training bookings, labels and duplicate groups must align.")

    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    folds = list(splitter.split(X_train, y_train, groups))
    for fit_rows, check_rows in folds:
        fit_groups = set(groups.iloc[fit_rows])
        check_groups = set(groups.iloc[check_rows])
        if fit_groups.intersection(check_groups):
            raise ValueError("A duplicate group appeared on both sides of a fold.")
        if y_train.iloc[fit_rows].nunique() != 2 or y_train.iloc[check_rows].nunique() != 2:
            raise ValueError("Both classes must appear on each side of a fold.")
    return folds


def evaluate_folds(pipeline, X_train, y_train, folds):
    start = perf_counter()
    scores = cross_validate(
        pipeline, X_train, y_train, cv=folds, scoring=SCORING, error_score="raise"
    )
    summary = cv_summary(scores)
    summary["seconds"] = perf_counter() - start
    return summary


def report_search(search, elapsed_seconds):
    results = search.cv_results_
    trials = []
    for index, parameters in enumerate(results["params"]):
        scores = cv_summary(results, index, search.n_splits_)
        print(f"{scores['f1']['mean']:.2%} mean F1 | {parameters}", flush=True)
        trials.append({"parameters": parameters, "cv": scores})
    print(f"Highest mean CV F1: {search.best_score_:.2%}")
    print(f"Search time: {elapsed_seconds:.2f} s")
    return {"seconds": elapsed_seconds, "trials": trials}
