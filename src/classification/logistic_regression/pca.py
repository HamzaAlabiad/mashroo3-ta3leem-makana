from time import perf_counter

from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline

from src.classification.cli import experiment_options, show_saved_result, show_training_result
from src.classification.cross_validation import evaluate_folds, make_folds
from src.classification.evaluation import evaluate_predictions
from src.classification.logistic_regression.tuned import make_classifier
from src.preprocessing.datasets import load_supervised_data


def build_pipeline(data):
    preprocessor = data["preprocessor"]
    classifier = make_classifier()
    return Pipeline([
        ("preprocessor", preprocessor),
        ("pca", PCA(n_components=30, svd_solver="arpack", random_state=42)),
        ("classifier", classifier),
    ])


def main():
    model = "logistic_regression"
    variant = "pca"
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
    variance = pipeline.named_steps["pca"].explained_variance_ratio_.sum()
    print(f"Variance retained by 30 components: {variance:.2%}")
    scores["retained_variance"] = float(variance)

    show_training_result(model, variant, metrics, scores, fit_seconds, options)


if __name__ == "__main__":
    main()
