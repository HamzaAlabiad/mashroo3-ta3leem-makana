"""Compare the eleven saved classifiers and build pipelines for a fresh fit."""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

from src.classification import cross_validation
from src.classification.modeling_pipeline import make_pipeline
from src.preprocessing.datasets import SAVED_DATA_REVISION

PROJECT = Path(__file__).resolve().parents[2]
OUTPUT = PROJECT / "outputs" / "classification" / "milestone2_five_fold"
RESULTS = OUTPUT.parent / "cli_suite"
FOREST_PCA = RESULTS / "random_forest_pca.json"
SUPPLEMENTAL_TEST = RESULTS / "supplemental_test.json"
INVESTIGATION = OUTPUT.parent / "f1_investigation"
CAT_FINAL = INVESTIGATION / "catboost_six_trial"
MODEL_NAMES = {
    "logistic_regression": "Logistic Regression",
    "decision_tree": "Decision Tree",
    "random_forest": "Random Forest",
    "catboost": "CatBoost",
}
VARIANT_NAMES = {"baseline": "Baseline", "tuned": "Tuned", "pca": "Tuned + PCA", "lda": "Tuned + LDA"}
MODEL_VARIANTS = {
    "logistic_regression": ("baseline", "tuned", "pca", "lda"),
    "decision_tree": ("baseline", "tuned"),
    "random_forest": ("baseline", "tuned", "pca"),
    "catboost": ("baseline", "tuned"),
}
CAT_WINNER = "cat600_d7_w106"


@dataclass(frozen=True)
class Configuration:
    model: str
    variant: str
    parameters: dict
    validation: dict | None = None
    test: dict | None = None
    fit_seconds: float | None = None
    test_fit_seconds: float | None = None
    retained_variance: float | None = None
    cv_f1: dict | None = None

    @property
    def key(self):
        return f"{self.model}_{self.variant}"

    def build(self):
        representation = "original"
        if self.variant in ("pca", "lda"):
            representation = self.variant
        return build_pipeline(self.model, self.parameters, representation)


def build_pipeline(model_name, parameters=None, representation="original"):
    from src.classification import catboost, decision_tree, logistic_regression, random_forest

    if model_name == "catboost":
        if representation != "original":
            raise ValueError("CatBoost uses native categorical inputs.")
        return catboost.make_pipeline(parameters)

    if model_name == "logistic_regression":
        classifier = logistic_regression.make_classifier()
    elif model_name == "decision_tree":
        classifier = decision_tree.make_classifier()
    elif model_name == "random_forest":
        classifier = random_forest.make_classifier()
    else:
        raise ValueError(f"Unknown model: {model_name}")

    if parameters:
        classifier.set_params(**parameters)
    return make_pipeline(classifier, representation)


def read_result(path):
    with path.open(encoding="utf-8") as stream:
        return json.load(stream)


def read_records():
    records = read_result(RESULTS / "records.json")
    if records["data_revision"] != SAVED_DATA_REVISION or records["threshold"] != 0.5:
        raise ValueError("The saved comparison uses a different dataset or cutoff.")
    return records


def load_catalog():
    configurations = []
    for result in read_records()["models"]:
        configurations.append(Configuration(**result))
    return configurations


def tuning_history(model):
    for search in read_records()["searches"][model]:
        yield search["title"], search["seconds"], search["trials"]


def make_folds(data):
    """Include the row fingerprints used by the original experiment scripts."""
    folds = cross_validation.make_folds(data)
    x_train = data["X_train"]
    groups = data["groups_train"]
    y_train = data["y_train"]
    details = []
    for train_rows, check_rows in folds:
        shared_groups = set(groups.iloc[train_rows]).intersection(groups.iloc[check_rows])
        row_ids = x_train.index.to_numpy(dtype="<i8")[check_rows]
        details.append({
            "fit_rows": len(train_rows),
            "check_rows": len(check_rows),
            "fit_cancellation_rate": float(y_train.iloc[train_rows].mean()),
            "check_cancellation_rate": float(y_train.iloc[check_rows].mean()),
            "shared_groups": len(shared_groups),
            "check_row_ids_sha256": hashlib.sha256(row_ids.tobytes()).hexdigest(),
        })
    return folds, details



if __name__ == "__main__":
    from src.classification.cli import main

    main(["compare"])
