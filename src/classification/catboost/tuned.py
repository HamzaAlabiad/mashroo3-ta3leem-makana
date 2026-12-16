from time import perf_counter

import numpy as np
from catboost import CatBoostClassifier
from sklearn.metrics import f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

from src.classification.catboost import baseline, native_categories
from src.classification.cli import experiment_options, show_saved_result, show_training_result
from src.classification.compare_models import load_catalog
from src.classification.cross_validation import evaluate_folds, make_folds
from src.classification.evaluation import evaluate_predictions, score_model
from src.preprocessing.datasets import load_supervised_data
from src.preprocessing.features import CLASSIFICATION_CATEGORICAL_FEATURES
from src.preprocessing.policies import make_category_replacement_transformer


def make_classifier():
    return CatBoostClassifier(
        iterations=600,
        depth=7,
        class_weights=[1.06, 1.0],
        learning_rate=0.05,
        cat_features=CLASSIFICATION_CATEGORICAL_FEATURES,
        random_seed=42,
        thread_count=4,
        verbose=False,
        allow_writing_files=False,
    )


def trial_settings():
    settings = [
        {"iterations": 400, "depth": 7},
        {"iterations": 400, "depth": 6, "class_weights": [1.06, 1.0]},
        {"iterations": 400, "depth": 7, "class_weights": [1.06, 1.0]},
        {"iterations": 600, "depth": 6},
    ]
    for depth in [6, 7]:
        for weight in [1.02, 1.04, 1.06]:
            settings.append({"iterations": 600, "depth": depth, "class_weights": [weight, 1.0]})
    return settings


def trial_pipeline(data, settings):
    pipeline = baseline.build_pipeline(data)
    pipeline.named_steps["classifier"].set_params(**settings)
    return pipeline


def run_trial(data, folds, settings):
    X_train = data["X_train"]
    y_train = data["y_train"]
    probabilities = np.empty(len(y_train))
    fold_scores = []
    start = perf_counter()
    for fit_rows, check_rows in folds:
        pipeline = trial_pipeline(data, settings)
        pipeline.fit(X_train.iloc[fit_rows], y_train.iloc[fit_rows])
        scores = pipeline.predict_proba(X_train.iloc[check_rows])[:, 1]
        probabilities[check_rows] = scores
        fold_scores.append(f1_score(y_train.iloc[check_rows], scores > 0.5))

    metrics = evaluate_predictions(y_train, probabilities > 0.5, probabilities)
    return {
        "settings": settings,
        "fold_scores": fold_scores,
        "mean_f1": float(np.mean(fold_scores)),
        "pr_auc": metrics["pr_auc"],
        "precision": metrics["precision"],
        "false_alarms": metrics["confusion_matrix"][0][1],
        "seconds": perf_counter() - start,
    }


def rank_by_score(trial):
    return trial["mean_f1"], trial["pr_auc"], trial["precision"]


def rank_by_alerts(trial):
    return trial["false_alarms"], -trial["mean_f1"], -trial["pr_auc"]


def shortlist(weighted_trials):
    eligible = [trial for trial in weighted_trials if trial["false_alarms"] <= 3666]
    if not eligible:
        raise ValueError("No weighted trial met the training false-alarm limit.")
    best = max(eligible, key=rank_by_score)
    alternatives = []
    for trial in eligible:
        fewer_alerts = trial["false_alarms"] < best["false_alarms"]
        similar_f1 = trial["mean_f1"] >= best["mean_f1"] - 0.004
        if fewer_alerts and similar_f1:
            alternatives.append(trial)
    if alternatives:
        return [best, min(alternatives, key=rank_by_alerts)]
    return [best]


def tune_model(data, folds):
    trials = []
    weighted_trials = []
    for settings in trial_settings():
        trial = run_trial(data, folds, settings)
        print(f"{settings} | mean F1 {trial['mean_f1']:.2%}", flush=True)
        trials.append(trial)
        if settings["iterations"] == 600 and "class_weights" in settings:
            weighted_trials.append(trial)

    forest = next(result for result in load_catalog() if result.key == "random_forest_tuned")
    target_f1 = forest.validation["f1"] + 0.005
    best_pipeline = None
    best_score = (0, 0)
    for trial in shortlist(weighted_trials):
        pipeline = trial_pipeline(data, trial["settings"])
        start = perf_counter()
        pipeline.fit(data["X_train"], data["y_train"])
        seconds = perf_counter() - start
        metrics = score_model(pipeline, data["X_validation"], data["y_validation"])
        false_alarms = metrics["confusion_matrix"][0][1]
        trial["validation_f1"] = metrics["f1"]
        trial["validation_false_alarms"] = false_alarms
        if metrics["f1"] < target_f1 or false_alarms > 800:
            continue
        score = (metrics["f1"], -false_alarms)
        if score > best_score:
            best_score = score
            best_pipeline = pipeline
            best_parameters = trial["settings"]
            fit_seconds = seconds

    if best_pipeline is None:
        raise ValueError("No candidate met both targets. Keep the reference Random Forest.")
    print("Selected CatBoost settings:", best_parameters)
    return best_pipeline, {
        "trials": trials,
        "best_parameters": best_parameters,
        "refit_seconds": fit_seconds,
    }


def build_pipeline(data):
    classifier = make_classifier()
    return Pipeline([
        ("category_rules", make_category_replacement_transformer()),
        ("strings", FunctionTransformer(native_categories)),
        ("classifier", classifier),
    ])


def main():
    model = "catboost"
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
