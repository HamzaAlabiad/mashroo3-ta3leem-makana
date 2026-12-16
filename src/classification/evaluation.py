"""Metrics, fitting times, and result tables shared by the classifiers."""

import csv
import json
from time import perf_counter

import numpy as np
from sklearn.metrics import (
    auc, confusion_matrix, f1_score, make_scorer, precision_recall_curve,
    precision_score, recall_score, roc_auc_score, roc_curve,
)

def pr_auc_score(y_true, cancellation_scores):
    precision, recall, _ = precision_recall_curve(y_true, cancellation_scores, pos_label=1)
    return float(auc(recall, precision))


SCORING = {
    "accuracy": "accuracy",
    "precision": make_scorer(precision_score, pos_label=1, zero_division=0),
    "recall": make_scorer(recall_score, pos_label=1, zero_division=0),
    "f1": make_scorer(f1_score, pos_label=1, zero_division=0),
    "roc_auc": "roc_auc",
    "pr_auc": make_scorer(pr_auc_score, response_method="predict_proba"),
}


def evaluate_validation(y_validation, validation_predictions, cancellation_probabilities):
    """Use Abdullah's class-1 metrics and accuracy derived from the matrix."""
    validation_precision = precision_score(
        y_validation, validation_predictions, zero_division=0,
    )
    validation_recall = recall_score(
        y_validation, validation_predictions, zero_division=0,
    )
    validation_f1 = f1_score(
        y_validation, validation_predictions, zero_division=0,
    )
    validation_confusion_matrix = confusion_matrix(
        y_validation, validation_predictions, labels=[0, 1],
    )
    validation_roc_auc = roc_auc_score(y_validation, cancellation_probabilities)
    validation_accuracy = (
        validation_confusion_matrix[0, 0] + validation_confusion_matrix[1, 1]
    ) / validation_confusion_matrix.sum()
    return {
        "accuracy": float(validation_accuracy),
        "precision": float(validation_precision),
        "recall": float(validation_recall),
        "f1": float(validation_f1),
        "roc_auc": float(validation_roc_auc),
        "confusion_matrix": validation_confusion_matrix.tolist(),
        "confusion_matrix_labels": [0, 1],
        "confusion_matrix_axes": {"rows": "actual", "columns": "predicted"},
    }


def score_model(pipeline, x, y):
    if list(pipeline.classes_) != [0, 1]:
        raise ValueError("Expected labels [0, 1].")
    cancellation_probabilities = pipeline.predict_proba(x)[:, 1]
    predictions = (cancellation_probabilities > 0.5).astype(int)
    return evaluate_predictions(y, predictions, cancellation_probabilities)


def evaluate_predictions(y, predictions, cancellation_probabilities):
    metrics = evaluate_validation(y, predictions, cancellation_probabilities)
    fpr, tpr, _ = roc_curve(y, cancellation_probabilities, pos_label=1)
    precision, recall, _ = precision_recall_curve(y, cancellation_probabilities, pos_label=1)
    metrics["pr_auc"] = float(auc(recall, precision))
    metrics["roc_curve"] = {"fpr": fpr.tolist(), "tpr": tpr.tolist()}
    metrics["pr_curve"] = {"recall": recall.tolist(), "precision": precision.tolist()}
    return metrics


def fit_model(pipeline, x_train, y_train):
    start = perf_counter()
    pipeline.fit(x_train, y_train)
    return perf_counter() - start


def cv_summary(results, index=None, fold_count=None):
    summary = {}
    for metric in SCORING:
        if index is None:
            scores = results["test_" + metric]
        else:
            scores = [results[f"split{fold}_test_{metric}"][index] for fold in range(fold_count)]
        summary[metric] = {
            "mean": float(np.mean(scores)),
            "std": float(np.std(scores)),
            "fold_scores": list(map(float, scores)),
        }
    return summary


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def write_comparison(path, candidates, partition):
    columns = ["candidate", "model", "representation", "fit_seconds", *SCORING]
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for candidate in candidates:
            row = {}
            for field in ("candidate", "model", "representation", "fit_seconds"):
                row[field] = candidate[field]
            for metric in SCORING:
                row[metric] = candidate[partition][metric]
            writer.writerow(row)


def save_plots(output, candidates, partition, filename=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import ConfusionMatrixDisplay

    output.mkdir(parents=True, exist_ok=True)
    stem = filename or partition
    figure, axes = plt.subplots(1, 2, figsize=(12, 5), layout="constrained")
    matrix_columns = min(3, len(candidates))
    matrix_rows = (len(candidates) + matrix_columns - 1) // matrix_columns
    matrices, matrix_axes = plt.subplots(
        matrix_rows, matrix_columns,
        figsize=(4 * matrix_columns, 3.5 * matrix_rows), squeeze=False, layout="constrained",
    )
    for row, matrix_axis in zip(candidates, matrix_axes.flat):
        metrics = row[partition]
        label = row["candidate"].replace("_", " ").title()
        roc = metrics["roc_curve"]
        pr = metrics["pr_curve"]
        axes[0].plot(roc["fpr"], roc["tpr"], label=f'{label} ({metrics["roc_auc"]:.3f})')
        axes[1].plot(pr["recall"], pr["precision"], label=f'{label} ({metrics["pr_auc"]:.3f})')
        ConfusionMatrixDisplay(
            np.asarray(metrics["confusion_matrix"]), display_labels=["Kept (0)", "Canceled (1)"],
        ).plot(ax=matrix_axis, cmap="Blues", colorbar=False)
        matrix_axis.set_title(label)
    for matrix_axis in list(matrix_axes.flat)[len(candidates):]:
        matrix_axis.set_visible(False)
    axes[0].plot([0, 1], [0, 1], color="gray", linestyle="--", linewidth=1)
    axes[0].set(xlabel="False positive rate", ylabel="True positive rate", title="ROC curve")
    axes[1].set(xlabel="Recall", ylabel="Precision", title="Precisionâ€“recall curve")
    for axis in axes:
        axis.set(xlim=(0, 1), ylim=(0, 1.02))
        axis.legend(fontsize=7, loc="lower right")
    figure.suptitle(f"{partition.title()} curves (area in parentheses)")
    matrices.suptitle(f"{partition.title()} confusion matrices")
    figure.savefig(output / f"{stem}_curves.png", dpi=160)
    matrices.savefig(output / f"{stem}_confusion_matrices.png", dpi=160)
    plt.close(figure)
    plt.close(matrices)
