"""Evaluate frozen classifiers or rebuild the selected inference artifact."""

import argparse
import hashlib
from importlib.metadata import version
import json

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from src.classification.compare_models import (
    OUTPUT, PROJECT, RESULTS, SUPPLEMENTAL_TEST, build_pipeline, load_catalog, read_result,
)
from src.classification.evaluation import fit_model, save_plots, score_model, write_comparison, write_json
from src.classification.predict import ARTIFACT
from src.preprocessing.datasets import (
    SAVED_DATA_REVISION,
    _load_source_and_membership,
    _source_ids,
    load_supervised_data,
)
from src.preprocessing.features import CLASSIFICATION_FEATURES, CLASSIFICATION_TARGET
from src.preprocessing.policies import prepare_task_rows


def load_frozen_selection():
    manifest = json.loads((OUTPUT / "development.json").read_text(encoding="utf-8"))
    if (manifest["fold_count"] != 5 or len(manifest["candidates"]) != 9
            or manifest["saved_data_revision"] != SAVED_DATA_REVISION):
        raise ValueError("Expected the frozen revised nine-candidate, five-fold experiment.")
    selected = next(row for row in manifest["candidates"]
                    if row["candidate"] == manifest["selected_candidate"])
    return manifest, selected


def build_frozen_pipeline(candidate):
    model = build_pipeline(candidate["model"], candidate["parameters"], candidate["representation"])
    if model.named_steps["classifier"].get_params() != candidate["classifier_settings"]:
        raise ValueError(f"Current classifier settings differ from frozen {candidate['candidate']}.")
    return model


def save_verified_pipeline(model, candidate, digest, verification_rows, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    try:
        joblib.dump({
            "pipeline": model,
            "selected_candidate": candidate,
            "development_sha256": digest,
        }, temporary)
        restored = joblib.load(temporary)["pipeline"]
        np.testing.assert_array_equal(model.predict(verification_rows), restored.predict(verification_rows))
        np.testing.assert_allclose(model.predict_proba(verification_rows),
                                   restored.predict_proba(verification_rows))
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
    print(f"Saved and verified: {path}", flush=True)


def build_artifact():
    _, selected = load_frozen_selection()
    data = load_supervised_data("classification")
    model = build_frozen_pipeline(selected)
    fit_model(model, data["X_train"], data["y_train"])
    digest = hashlib.sha256((OUTPUT / "development.json").read_bytes()).hexdigest()
    save_verified_pipeline(model, selected["candidate"], digest, data["X_validation"].iloc[:10], ARTIFACT)


def load_test_partition():
    """Load the eligible saved test rows using the shared classification policy."""
    source, membership = _load_source_and_membership()
    test_rows = source.loc[membership.index[membership["Split"].eq("test")]]
    eligible, audit = prepare_task_rows(test_rows, "classification", _source_ids(test_rows))
    x_test = eligible[CLASSIFICATION_FEATURES]
    y_test = pd.to_numeric(eligible[CLASSIFICATION_TARGET], errors="raise").astype(int)
    return x_test, y_test, audit


def finalize():
    final_json = OUTPUT / "final_test.json"
    if final_json.exists():
        raise SystemExit("Final results already exist. Use the recorded results.")
    manifest, selected = load_frozen_selection()
    frozen_digest = hashlib.sha256((OUTPUT / "development.json").read_bytes()).hexdigest()
    # Validate all frozen pipelines before reading the test partition.
    pipelines = [build_frozen_pipeline(row) for row in manifest["candidates"]]
    data = load_supervised_data("classification")
    x_test, y_test, audit = load_test_partition()
    final_rows = []
    for candidate, model in zip(manifest["candidates"], pipelines, strict=True):
        print(f"Final evaluation: {candidate['candidate']}", flush=True)
        fit_seconds = fit_model(model, data["X_train"], data["y_train"])
        final_rows.append({
            "candidate": candidate["candidate"], "model": candidate["model"],
            "representation": candidate["representation"], "fit_seconds": fit_seconds,
            "test": score_model(model, x_test, y_test),
        })
    write_comparison(OUTPUT / "test_comparison.csv", final_rows, "test")
    save_plots(OUTPUT, final_rows, "test")
    write_json(final_json, {
        "selected_candidate": selected["candidate"], "test_rows": len(y_test),
        "development_sha256": frozen_digest,
        "prior_test_evaluation": "The same split was evaluated by the earlier three-fold revision.",
        "excluded_test_rows": int((~audit["included"]).sum()), "candidates": final_rows,
    })


CANDIDATES = ("random_forest_pca", "catboost_baseline")


def file_digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def protected_files():
    paths = [PROJECT / "data" / name for name in ("H2.csv", "split_membership.csv")]
    paths.extend((OUTPUT / "development.json", OUTPUT / "final_test.json"))
    paths.append(OUTPUT.parent / "f1_investigation" / "catboost_six_trial" / "test_comparison.json")
    return {path: file_digest(path) for path in paths}


def fit_row(row, data):
    model = row.build()
    seconds = fit_model(model, data["X_train"], data["y_train"])
    validation = score_model(model, data["X_validation"], data["y_validation"])
    if validation["confusion_matrix"] != row.validation["confusion_matrix"]:
        raise ValueError(f"The refit did not reproduce the saved validation scores for {row.key}.")
    print(f"Reproduced {row.key} validation confusion matrix. Fit: {seconds:.1f}s.", flush=True)
    return model, seconds


def finalize_supplement():
    if SUPPLEMENTAL_TEST.is_file():
        print(f"Saved comparison already exists: {SUPPLEMENTAL_TEST}")
        return
    protected = protected_files()
    selected = [row for row in load_catalog() if row.key in CANDIDATES]
    if len(selected) != len(CANDIDATES) or any(row.test or not row.validation for row in selected):
        raise ValueError("Expected two validated configurations without a saved test score.")
    frozen_path = RESULTS / "frozen_supplemental_test.json"
    frozen = {
        "threshold": 0.5, "threshold_operator": ">", "data_revision": SAVED_DATA_REVISION,
        "versions": {name: version(name) for name in ("scikit-learn", "catboost")},
        "prior_test_use": "This test partition was scored by earlier frozen experiments.",
        "models": [{
            "name": row.key, "model": row.model, "variant": row.variant, "parameters": row.parameters,
            "transform": {"pca_components": 30, "solver": "arpack", "random_state": 42}
                         if row.variant == "pca" else "native categorical preparation",
            "validation_confusion_matrix": row.validation["confusion_matrix"],
        } for row in selected],
    }
    if frozen_path.is_file() and read_result(frozen_path) != frozen:
        raise ValueError("Refusing to replace a different frozen test comparison.")
    if not frozen_path.is_file():
        write_json(frozen_path, frozen)
    print("Both configurations frozen. Fitting on 55,299 training bookings.", flush=True)
    data = load_supervised_data("classification")
    fitted = []
    for row in selected:
        fitted.append(fit_row(row, data))

    x_test, y_test, audit = load_test_partition()
    if len(y_test) != 12065 or not audit["included"].all():
        raise ValueError("The saved test set must contain 12,065 eligible bookings.")
    results = []
    for spec, (model, seconds) in zip(frozen["models"], fitted, strict=True):
        test = score_model(model, x_test, y_test)
        if sum(map(sum, test["confusion_matrix"])) != len(y_test):
            raise ValueError("Missing test predictions.")
        results.append({**spec, "fit_seconds": seconds, "test": test})
        print(spec["name"], [(name, test[name]) for name in (
            "f1", "precision", "recall", "accuracy", "roc_auc", "pr_auc", "confusion_matrix",
        )], flush=True)
    if protected_files() != protected:
        raise ValueError("Data or previous results changed during the comparison.")
    write_json(SUPPLEMENTAL_TEST, {
        "manifest_sha256": file_digest(frozen_path), "data_revision": SAVED_DATA_REVISION,
        "threshold": 0.5, "test_rows": len(y_test), "training_rows": len(data["y_train"]),
        "prior_test_use": frozen["prior_test_use"], "models": results,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--supplement", action="store_true")
    action.add_argument("--build-artifact", action="store_true",
                        help="Rebuild the selected pipeline without accessing test data.")
    args = parser.parse_args()
    with threadpool_limits(limits=2):
        if args.supplement:
            finalize_supplement()
        elif args.build_artifact:
            build_artifact()
        else:
            finalize()


if __name__ == "__main__":
    main()
