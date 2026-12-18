"""Rebuild the frozen Milestone 2 ADR artifact without reading final-test data."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.preprocessing.datasets import load_supervised_data

from .artifact import (
    file_sha256,
    load_regression_artifact,
    predict_frame,
    save_regression_artifact,
)
from .constants import FEATURES
from .diagnostics import write_json
from .finalize_milestone2 import (
    ARTIFACT_PATH,
    EXAMPLE_PATH,
    FINAL_RESULTS_PATH,
    MODEL_LABELS,
    PCA_RESULTS_PATH,
    VALIDATION_RESULTS_PATH,
    _build_selected_model,
    _current_revision,
    _freeze_selection,
)


def _read_json(path: Path) -> dict:
    with path.open(encoding="utf-8") as stream:
        return json.load(stream)


def load_frozen_selection() -> dict:
    """Reconstruct and verify the selection made before final-test evaluation."""
    selection = _freeze_selection(
        _read_json(VALIDATION_RESULTS_PATH),
        _read_json(PCA_RESULTS_PATH),
    )
    recorded = _read_json(FINAL_RESULTS_PATH)["selection"]
    if selection != recorded:
        raise ValueError("Recorded final selection differs from validation-only evidence.")
    return selection


def build_final_artifact(
    *,
    artifact_path: Path = ARTIFACT_PATH,
    example_path: Path = EXAMPLE_PATH,
) -> dict:
    """Fit the frozen model on development data and verify its saved form."""
    selection = load_frozen_selection()
    development = load_supervised_data("regression")
    x_development = pd.concat(
        [development["X_train"], development["X_validation"]], axis=0,
    )
    y_development = pd.concat(
        [development["y_train"], development["y_validation"]], axis=0,
    )
    if tuple(x_development.columns) != FEATURES:
        raise AssertionError("Artifact-training feature schema changed.")

    revision = _current_revision()
    model = _build_selected_model(selection, development["preprocessor"])
    model.fit(x_development, y_development)
    model_label = f"Milestone 2 final {MODEL_LABELS[selection['model']]}"
    save_regression_artifact(
        model,
        artifact_path,
        {
            "selection": selection,
            "development_rows": int(len(x_development)),
            "source_revision": revision,
            "final_test_metrics_in_artifact": False,
        },
        model_label=model_label,
        team_commit=revision,
    )

    example_row = development["X_validation"].dropna().iloc[[0]].copy()
    example_record = {
        column: (value.item() if isinstance(value, np.generic) else value)
        for column, value in example_row.iloc[0].items()
    }
    write_json(example_path, example_record)
    restored = load_regression_artifact(artifact_path)
    original_prediction = np.asarray(model.predict(example_row), dtype=float)
    restored_prediction = predict_frame(restored, example_row)
    reload_difference = float(np.max(np.abs(original_prediction - restored_prediction)))
    if reload_difference > 1e-12:
        raise AssertionError("Reloaded final artifact changed its prediction.")
    return {
        "artifact": str(artifact_path),
        "sha256": file_sha256(artifact_path),
        "model_label": model_label,
        "selection": selection,
        "development_rows": int(len(x_development)),
        "example_input": str(example_path),
        "example_prediction": float(restored_prediction[0]),
        "reload_prediction_difference": reload_difference,
        "final_test_data_read": False,
    }
