"""Logistic Regression settings and the standalone Milestone 1 runner."""

import json
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

from .baseline import build_pipeline

from src.classification.evaluation import evaluate_validation
from src.preprocessing.datasets import load_supervised_data
from src.preprocessing.features import (
    CLASSIFICATION_CATEGORICAL_FEATURES,
    CLASSIFICATION_NUMERIC_FEATURES,
    PREDICTION_POINT,
)


def run_milestone1():
    """Load, fit once, evaluate validation data, and export reproducible results."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import ConfusionMatrixDisplay

    data = load_supervised_data("classification")
    baseline = build_pipeline(data)

    training_started = perf_counter()
    baseline.fit(data["X_train"], data["y_train"])
    training_seconds = perf_counter() - training_started

    classifier = baseline.named_steps["classifier"]
    if classifier.classes_.tolist() != [0, 1]:
        raise ValueError("Expected class order [0, 1] before choosing probability column 1.")

    validation_predictions = baseline.predict(data["X_validation"])
    cancellation_probabilities = baseline.predict_proba(data["X_validation"])[:, 1]
    metrics = evaluate_validation(
        data["y_validation"], validation_predictions, cancellation_probabilities,
    )

    result = {
        "task": "classification",
        "target": "IsCanceled",
        "positive_class": 1,
        "model": "LogisticRegression",
        "experiment": "untuned_baseline",
        "prediction_point": PREDICTION_POINT,
        "settings": {
            "C": classifier.C,
            "solver": classifier.solver,
            "max_iter": classifier.max_iter,
            "l1_ratio": classifier.l1_ratio,
            "regularization": "L2",
            "class_weight": classifier.class_weight,
            "tol": classifier.tol,
        },
        "decision_threshold": 0.5,
        "prediction_rule": "sklearn predict; probability-column 1 denotes cancellation",
        "actual_iterations": classifier.n_iter_.tolist(),
        "training_seconds": training_seconds,
        "train_samples": len(data["X_train"]),
        "validation_samples": len(data["X_validation"]),
        "source_input_count": data["X_train"].shape[1],
        "encoded_input_count": len(
            baseline.named_steps["preprocessor"].get_feature_names_out()
        ),
        "numeric_features": CLASSIFICATION_NUMERIC_FEATURES.copy(),
        "categorical_features": CLASSIFICATION_CATEGORICAL_FEATURES.copy(),
        "split": {
            "membership_file": "data/split_membership.csv",
            "method": "saved two-stage GroupShuffleSplit",
            "seed": 42,
            "target_group_proportions": [0.70, 0.15, 0.15],
        },
        "excluded_train_samples": int((~data["audit_train"]["included"]).sum()),
        "excluded_validation_samples": int((~data["audit_validation"]["included"]).sum()),
        "versions": {name: version(name) for name in [
            "scikit-learn", "pandas", "numpy", "scipy", "matplotlib",
        ]},
        "final_test_evaluated": False,
        "validation": metrics,
    }

    project_root = Path(__file__).resolve().parents[3]
    output_folder = project_root / "outputs" / "classification"
    output_folder.mkdir(parents=True, exist_ok=True)
    metrics_path = output_folder / "validation_metrics.json"
    metrics_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")

    figure, axis = plt.subplots(figsize=(7, 5.4))
    ConfusionMatrixDisplay.from_predictions(
        data["y_validation"], validation_predictions,
        labels=[0, 1], display_labels=["Not canceled (0)", "Canceled (1)"],
        values_format="d", cmap="Blues", colorbar=False, ax=axis,
    )
    axis.set_title("Untuned Logistic Regression - Validation")
    figure.tight_layout()
    figure_path = output_folder / "validation_confusion_matrix.png"
    figure.savefig(figure_path, dpi=200)
    plt.close(figure)

    print("Untuned Logistic Regression - validation results")
    for name in ["accuracy", "precision", "recall", "f1", "roc_auc"]:
        print(f"{name}: {metrics[name]:.12f}")
    print("Confusion matrix [actual rows, predicted columns; labels 0, 1]:")
    for row in metrics["confusion_matrix"]:
        print(row)
    print(f"Training duration: {training_seconds:.3f} seconds")
    print(f"Actual optimizer iterations: {result['actual_iterations']}")
    print(f"Metrics: {metrics_path}")
    print(f"Figure: {figure_path}")
    print("Final test partition was not evaluated.")
