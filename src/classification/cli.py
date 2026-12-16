"""Classification commands for the project terminal application."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import pandas as pd
from threadpoolctl import threadpool_limits

from src.classification.compare_models import (
    MODEL_NAMES, MODEL_VARIANTS, PROJECT, RESULTS, VARIANT_NAMES, load_catalog, tuning_history,
)
from src.classification.evaluation import fit_model, score_model, write_json
from src.classification.final_evaluation import save_verified_pipeline
from src.classification.predict import ARTIFACT, load_classifier, predict_booking
from src.preprocessing.datasets import load_supervised_data

ARTIFACTS = ARTIFACT.parent / "cli"
BOOKING_EXAMPLES = PROJECT / "examples" / "bookings"
EXAMPLE_COUNT = 20
SUMMARY = ("f1", "precision", "recall", "false_positives", "false_negatives")
AUC_METRICS = ("roc_auc", "pr_auc")
DETAILS = ("accuracy", *AUC_METRICS, "confusion_matrix")
LABELS = {
    "f1": "F1", "precision": "Precision", "recall": "Recall", "false_positives": "False alarms",
    "false_negatives": "Missed", "accuracy": "Accuracy", "roc_auc": "ROC-AUC", "pr_auc": "PR-AUC",
}


def table(headers, rows, number_columns=()):
    widths = [len(title) for title in headers]
    for row in rows:
        for index, value in enumerate(row):
            widths[index] = max(widths[index], len(str(value)))

    def print_row(row):
        cells = []
        for index, value in enumerate(row):
            text = str(value)
            if index in number_columns:
                cells.append(text.rjust(widths[index]))
            else:
                cells.append(text.ljust(widths[index]))
        print("  ".join(cells).rstrip())

    print_row(headers)
    print_row(["-" * width for width in widths])
    for row in rows:
        print_row(row)


def result_value(metrics, key):
    if metrics is None:
        return None
    if key == "false_positives":
        return metrics["confusion_matrix"][0][1]
    if key == "false_negatives":
        return metrics["confusion_matrix"][1][0]
    return metrics[key]


def display_value(metrics, key):
    value = result_value(metrics, key)
    if value is None:
        return "Unavailable"
    return f"{value:,}" if key in ("false_positives", "false_negatives") else f"{value:.2%}"


def display_details(row, split):
    metrics = row.validation if split == "validation" else row.test
    print(f"\n{MODEL_NAMES[row.model]} | {VARIANT_NAMES[row.variant]}")
    if metrics is None:
        print(f"{split.title()} result: Unavailable")
        return
    seconds = row.fit_seconds if split == "validation" else row.test_fit_seconds
    duration = "Unavailable" if seconds is None else f"{seconds:.2f} s"
    values = []
    for key in ("f1", "precision", "recall", "accuracy", "roc_auc", "pr_auc"):
        values.append(f"{LABELS[key]} {display_value(metrics, key)}")
    print("  ".join(values))
    print(f"Fit time: {duration} | Classifier overrides: {json.dumps(row.parameters, sort_keys=True)}")
    if row.retained_variance is not None:
        print(f"PCA retained variance: {row.retained_variance:.2%}")
    matrix = metrics["confusion_matrix"]
    table(("Confusion matrix", "Predicted go ahead", "Predicted canceled"),
          [("Actual went ahead", f"{matrix[0][0]:,}", f"{matrix[0][1]:,}"),
           ("Actual canceled", f"{matrix[1][0]:,}", f"{matrix[1][1]:,}")], (1, 2))


def matching_rows(model, variant):
    rows = []
    for result in load_catalog():
        if model and result.model != model:
            continue
        if variant and result.variant != variant:
            continue
        rows.append(result)
    if not rows:
        raise ValueError(f"No configuration for model {model!r} and variant {variant!r}.")
    return rows


def compare(args):
    rows = matching_rows(args.model, args.variant)
    count = 11966 if args.split == "validation" else 12065
    print(f"{args.split.upper()} | {count:,} bookings | cutoff 0.50 | class 1 = canceled")
    if args.details or len(rows) == 1:
        for row in rows:
            display_details(row, args.split)
        return
    columns = SUMMARY + AUC_METRICS
    headers = ["Model", "Variant"]
    for metric in columns:
        headers.append(LABELS[metric])

    comparison = []
    for result in rows:
        metrics = result.validation if args.split == "validation" else result.test
        cells = [MODEL_NAMES[result.model], VARIANT_NAMES[result.variant]]
        for metric in columns:
            cells.append(display_value(metrics, metric))
        comparison.append(cells)
    table(headers, comparison, range(2, len(headers)))
    print("\nUse --details or select a model and variant for accuracy, fit times, and confusion matrices.")


def analyze(_args):
    data = load_supervised_data("classification")
    count = pd.read_csv(PROJECT / "data" / "split_membership.csv", usecols=["Split"])["Split"].value_counts()
    train = data["y_train"]
    print(f"City Hotel H2 | {int(count.sum()):,} bookings | {data['X_train'].shape[1]} classification inputs")
    table(("Saved split", "Bookings"), [(name.title(), f"{count[name]:,}")
                                       for name in ("train", "validation", "test")], (1,))
    print(f"\nTraining cancellation balance: {int(train.sum()):,} canceled ({train.mean():.2%})")
    eda = PROJECT / "outputs" / "training_lead_time_relationships.csv"
    if eda.is_file():
        with eda.open(encoding="utf-8-sig") as stream:
            rows = list(csv.DictReader(stream))
        if rows:
            print("\nSaved training-only analysis by booking lead time")
            table(("Lead time (days)", "Bookings", "Median ADR", "Canceled"),
                  [(row["LeadTimeBand"], f"{int(row['Bookings']):,}", f"{float(row['MedianADR']):.2f}",
                    f"{float(row['CancellationPercent']):.2f}%") for row in rows], (1, 2, 3))


def selected_configuration(args):
    return matching_rows(args.model, args.variant)[0]


def artifact_path(key):
    return ARTIFACTS / f"{key}.joblib"


def build_selected_pipeline(result, data):
    from src.classification.catboost import baseline as catboost_baseline, tuned as catboost_tuned
    from src.classification.decision_tree import baseline as tree_baseline, tuned as tree_tuned
    from src.classification.logistic_regression import baseline as logistic_baseline, tuned as logistic_tuned
    from src.classification.logistic_regression import lda as logistic_lda, pca as logistic_pca
    from src.classification.random_forest import baseline as forest_baseline, tuned as forest_tuned
    from src.classification.random_forest import pca as forest_pca

    experiments = {
        "logistic_regression_baseline": logistic_baseline,
        "logistic_regression_tuned": logistic_tuned,
        "logistic_regression_pca": logistic_pca,
        "logistic_regression_lda": logistic_lda,
        "decision_tree_baseline": tree_baseline,
        "decision_tree_tuned": tree_tuned,
        "random_forest_baseline": forest_baseline,
        "random_forest_tuned": forest_tuned,
        "random_forest_pca": forest_pca,
        "catboost_baseline": catboost_baseline,
        "catboost_tuned": catboost_tuned,
    }
    experiment = experiments[result.key]
    pipeline = experiment.build_pipeline(data)
    settings = pipeline.named_steps["classifier"].get_params()
    for name, expected in result.parameters.items():
        if settings[name] != expected:
            raise ValueError(f"{name} differs from the saved settings for {result.key}.")
    return pipeline


def train(args):
    row = selected_configuration(args)
    data = load_supervised_data("classification")
    pipeline = build_selected_pipeline(row, data)
    training_seconds = fit_model(pipeline, data["X_train"], data["y_train"])
    validation = score_model(pipeline, data["X_validation"], data["y_validation"])
    if row.validation is not None and validation["confusion_matrix"] != row.validation["confusion_matrix"]:
        raise ValueError(f"Refit did not reproduce the saved validation confusion matrix for {row.key}.")
    booking_rows = data["X_validation"].iloc[:10]
    settings = json.dumps([row.key, row.parameters], sort_keys=True).encode()
    save_verified_pipeline(pipeline, row.key, hashlib.sha256(settings).hexdigest(), booking_rows, artifact_path(row.key))
    print(f"{MODEL_NAMES[row.model]} | {VARIANT_NAMES[row.variant]} | fit {training_seconds:.2f}s")
    print(f"Validation F1: {validation['f1']:.2%} on {len(data['y_validation']):,} bookings")


def example_number(value):
    try:
        number = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"choose an example number from 1 to {EXAMPLE_COUNT}") from None
    if not 1 <= number <= EXAMPLE_COUNT:
        raise argparse.ArgumentTypeError(f"choose an example number from 1 to {EXAMPLE_COUNT}")
    return number


def load_prediction_model(model, variant):
    if variant not in MODEL_VARIANTS[model]:
        raise ValueError(f"No configuration for model {model!r} and variant {variant!r}.")
    path = artifact_path(f"{model}_{variant}")
    if not path.is_file():
        command = rf".\.venv\Scripts\python.exe main.py train --model {model} --variant {variant}"
        raise FileNotFoundError(f"Model artifact is missing. Build it with: {command}")
    return load_classifier(path)


def example_path(number):
    return BOOKING_EXAMPLES / f"booking_{number:02}.json"


def predict(args):
    model = load_prediction_model(args.model, args.variant)
    booking_path = example_path(args.example) if args.example is not None else args.input
    booking = json.loads(booking_path.read_text(encoding="utf-8-sig"))
    print(json.dumps(predict_booking(booking, model), indent=2))


def predict_examples(_args):
    catboost = load_prediction_model("catboost", "tuned")
    forest = load_prediction_model("random_forest", "tuned")
    rows = []
    for number in range(1, EXAMPLE_COUNT + 1):
        booking = json.loads(example_path(number).read_text(encoding="utf-8-sig"))
        cat_prediction = predict_booking(booking, catboost)
        forest_prediction = predict_booking(booking, forest)
        rows.append((
            f"{number:02}",
            cat_prediction["IsCanceled"],
            f"{cat_prediction['cancellation_probability']:.2%}",
            forest_prediction["IsCanceled"],
            f"{forest_prediction['cancellation_probability']:.2%}",
        ))

    print(f"{EXAMPLE_COUNT} synthetic bookings | Tuned models | cutoff 0.50")
    table(("Example", "CatBoost class", "CatBoost cancel %", "Random Forest class", "Random Forest cancel %"),
          rows, (1, 2, 3, 4))
    print("Class 1 = predicted to cancel. Class 0 = predicted to go ahead.")


def tuning(args):
    row = matching_rows(args.model, "tuned")[0]
    print(f"{MODEL_NAMES[row.model]} | saved five-fold tuning results")
    print(f"Selected overrides: {json.dumps(row.parameters, sort_keys=True)}")
    for name, seconds, trials in tuning_history(row.model):
        print(f"\n{name} | {len(trials)} trials | {seconds:.2f}s recorded search time")
        rows = []
        for trial in trials:
            scores = trial["cv"]["f1"]
            fold_scores = " ".join(f"{value:.2%}" for value in scores["fold_scores"])
            settings = json.dumps(trial["parameters"], sort_keys=True)
            rows.append([f"{scores['mean']:.2%}", f"{scores['std']:.2%}", fold_scores, settings])
        table(["Mean F1", "Fold SD", "Fold F1 scores", "Settings"], rows, (0, 1))


def experiment_options(model, variant):
    parser = argparse.ArgumentParser(description=f"{MODEL_NAMES[model]} | {VARIANT_NAMES[variant]}")
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--train", action="store_true", help="Run five folds and fit on all training rows.")
    parser.set_defaults(tune=False)
    if variant == "tuned":
        action.add_argument("--tune", action="store_true", help="Search by mean cancellation F1 and refit.")
    if model == "logistic_regression" and variant == "baseline":
        action.add_argument("--milestone1", action="store_true")
    parser.add_argument("--save", action="store_true", help="Save fresh development metrics.")
    options = parser.parse_args()
    if options.save and not (options.train or options.tune):
        parser.error("--save requires --train or --tune")
    return options


def show_saved_result(model, variant):
    result = matching_rows(model, variant)[0]
    print("Saved validation results | cutoff 0.50")
    print(f"Five-fold F1: {result.cv_f1['mean']:.2%} | SD: {result.cv_f1['std']:.2%}")
    display_details(result, "validation")


def show_training_result(model, variant, metrics, scores, fit_seconds, options):
    print(f"{MODEL_NAMES[model]} | {VARIANT_NAMES[variant]} | validation")
    if options.train:
        print(f"Five-fold F1: {scores['f1']['mean']:.2%} | SD: {scores['f1']['std']:.2%}")
    for metric in SUMMARY + ("accuracy", "roc_auc", "pr_auc"):
        print(f"{LABELS[metric]}: {display_value(metrics, metric)}")
    print("Confusion matrix (actual rows, predicted columns)")
    for row in metrics["confusion_matrix"]:
        print(row)
    print(f"Fit time: {fit_seconds:.2f} s")
    if options.save:
        run_type = "search" if options.tune else "refit"
        path = RESULTS / "development" / f"{model}_{variant}_{run_type}.json"
        write_json(path, {
            "model": model,
            "variant": variant,
            "fit_seconds": fit_seconds,
            "cross_validation": scores,
            "validation": metrics,
        })
        print(f"Saved {path}")


def evaluate(_args):
    rows = load_catalog()
    for split in ("validation", "test"):
        path = RESULTS / f"{split}_comparison.csv"
        fields = ("model", "variant", "fit_seconds", *SUMMARY, *DETAILS)
        with path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            for row in rows:
                metrics = row.validation if split == "validation" else row.test
                seconds = row.fit_seconds if split == "validation" else row.test_fit_seconds
                record = {"model": row.model, "variant": row.variant, "fit_seconds": seconds}
                for metric in SUMMARY + DETAILS:
                    record[metric] = result_value(metrics, metric)
                writer.writerow(record)
        print(f"Saved {len(rows)} comparison rows: {path}")


def model_options(parser, default_model=None, default_variant=None):
    parser.add_argument("--model", choices=MODEL_NAMES, default=default_model)
    parser.add_argument("--variant", choices=VARIANT_NAMES, default=default_variant)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    analyze_parser = commands.add_parser("analyze", help="Show H2 dataset and training-only analysis.")
    analyze_parser.set_defaults(run=analyze)

    comparison = commands.add_parser("compare", help="Display saved validation or test metrics.")
    comparison.add_argument("--split", choices=("validation", "test"), default="validation")
    comparison.add_argument("--details", action="store_true", help="Show fit times and labeled confusion matrices.")
    model_options(comparison)
    comparison.set_defaults(run=compare)

    export = commands.add_parser("evaluate", help="Export the saved comparisons.")
    export.set_defaults(run=evaluate)

    training = commands.add_parser("train", help="Fit one frozen configuration and save its pipeline.")
    model_options(training, "catboost", "tuned")
    training.set_defaults(run=train)

    inference = commands.add_parser("predict", help="Predict cancellation for one JSON booking.")
    model_options(inference, "catboost", "tuned")
    booking = inference.add_mutually_exclusive_group(required=True)
    booking.add_argument("--input", type=Path, help="JSON file containing one booking.")
    booking.add_argument("--example", type=example_number, metavar="NUMBER",
                         help=f"Numbered synthetic booking (1-{EXAMPLE_COUNT}).")
    inference.set_defaults(run=predict)

    examples = commands.add_parser(
        "predict-examples", help="Compare tuned CatBoost and Random Forest on all numbered bookings.",
    )
    examples.set_defaults(run=predict_examples)

    search = commands.add_parser("tuning", help="Inspect a model's recorded hyperparameter search.")
    search.add_argument("--model", choices=MODEL_NAMES, required=True)
    search.set_defaults(run=tuning)

    args = parser.parse_args(argv)
    try:
        with threadpool_limits(limits=2):
            args.run(args)
    except (OSError, ValueError) as error:
        parser.error(str(error))
