from time import perf_counter

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline

from src.classification.cli import experiment_options, show_saved_result, show_training_result
from src.classification.cross_validation import evaluate_folds, make_folds, report_search
from src.classification.evaluation import SCORING, evaluate_predictions
from src.classification.random_forest import baseline
from src.preprocessing.datasets import load_supervised_data


def make_classifier():
    return RandomForestClassifier(
        n_estimators=160,
        max_depth=None,
        min_samples_leaf=1,
        max_features=0.10,
        random_state=42,
        n_jobs=4,
    )


def tune_model(data, folds):
    pipeline = baseline.build_pipeline(data)
    original_grid = {
        "classifier__max_depth": [16, None],
        "classifier__min_samples_leaf": [2, 8],
    }
    expanded_grid = {
        "classifier__max_depth": [None, 24],
        "classifier__min_samples_leaf": [1, 2, 4],
    }
    extra_trees_and_features = {
        "classifier__n_estimators": [160],
        "classifier__max_features": ["sqrt", 0.08],
    }
    extra_features = {"classifier__max_features": [0.08]}
    pilot = [
        {"classifier__n_estimators": [160], "classifier__max_features": [0.10]},
        {"classifier__n_estimators": [160], "classifier__max_features": [0.08],
         "classifier__min_samples_leaf": [3]},
    ]
    parameter_grid = [original_grid, expanded_grid, extra_features, extra_trees_and_features] + pilot
    search = GridSearchCV(
        estimator=pipeline,
        param_grid=parameter_grid,
        scoring=SCORING,
        cv=folds,
        refit="f1",
        error_score="raise",
        verbose=1,
    )
    start = perf_counter()
    search.fit(data["X_train"], data["y_train"])
    search_results = report_search(search, perf_counter() - start)
    search_results["refit_seconds"] = search.refit_time_
    search_results["best_parameters"] = search.best_params_
    print("Best parameters:", search.best_params_)
    return search.best_estimator_, search_results


def build_pipeline(data):
    preprocessor = data["preprocessor"]
    classifier = make_classifier()
    return Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", classifier),
    ])


def main():
    model = "random_forest"
    variant = "tuned"
    options = experiment_options(model, variant)
    if not options.train and not options.tune:
        show_saved_result(model, variant)
        return

    data = load_supervised_data("classification")
    X_train = data["X_train"]
    y_train = data["y_train"]
    X_validation = data["X_validation"]
    y_validation = data["y_validation"]
    folds = make_folds(data)

    if options.tune:
        pipeline, scores = tune_model(data, folds)
        fit_seconds = scores["refit_seconds"]
    else:
        pipeline = build_pipeline(data)
        scores = evaluate_folds(pipeline, X_train, y_train, folds)
        start = perf_counter()
        pipeline.fit(X_train, y_train)
        fit_seconds = perf_counter() - start

    if list(pipeline.classes_) != [0, 1]:
        raise ValueError("Expected cancellation to be class 1.")
    cancellation_probabilities = pipeline.predict_proba(X_validation)[:, 1]
    predicted_classes = (cancellation_probabilities > 0.5).astype(int)
    metrics = evaluate_predictions(y_validation, predicted_classes, cancellation_probabilities)

    show_training_result(model, variant, metrics, scores, fit_seconds, options)


if __name__ == "__main__":
    main()
