"""Persistence and inference contracts for fitted ADR pipelines."""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.utils.validation import check_is_fitted

from .constants import FEATURES, MODEL_LABEL, PREDICTION_POINT, TARGET, TEAM_COMMIT


ARTIFACT_FORMAT_VERSION = 1


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while True:
            chunk = stream.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def csv_sha256(path: Path) -> str:
    """Normalize only CRLF line endings when checking the two protected CSVs."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for line in stream:
            digest.update(line.replace(b"\r\n", b"\n"))
    return digest.hexdigest()


def current_source_revision(project_root: Path) -> str:
    """Read this checkout's HEAD or the revision stamped by git archive."""
    if (project_root / ".git").exists():
        try:
            return subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=project_root, text=True,
            ).strip()
        except (FileNotFoundError, subprocess.CalledProcessError):
            pass

    revision_file = project_root / "REVISION"
    if revision_file.is_file():
        revision = revision_file.read_text(encoding="utf-8").strip()
        if re.fullmatch(r"[0-9a-f]{40}", revision):
            return revision
    return "unknown (unversioned source)"


def read_json(path: Path):
    with path.open(encoding="utf-8") as stream:
        return json.load(stream)


def validate_inference_frame(data: pd.DataFrame) -> pd.DataFrame:
    if not isinstance(data, pd.DataFrame):
        raise TypeError("Inference input must be a pandas DataFrame.")
    if not data.columns.is_unique:
        raise ValueError("Inference columns must be unique.")
    expected = set(FEATURES)
    actual = set(data.columns)
    missing = sorted(expected - actual)
    extra = sorted(actual - expected)
    if missing or extra:
        raise ValueError(f"Inference schema mismatch. Missing={missing}; extra={extra}")
    if data.empty:
        raise ValueError("Inference input must contain at least one record.")
    return data.loc[:, list(FEATURES)].copy()


def save_regression_artifact(
    model,
    path: Path,
    metadata: dict,
    *,
    model_label: str,
    team_commit: str,
) -> None:
    check_is_fitted(model)
    if not model_label.strip() or not team_commit.strip():
        raise ValueError("Artifact model label and source revision are required.")
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "artifact_format_version": ARTIFACT_FORMAT_VERSION,
        "model_label": model_label,
        "target": TARGET,
        "prediction_point": PREDICTION_POINT,
        "feature_columns": list(FEATURES),
        "team_commit": team_commit,
        "model": model,
        "metadata": metadata,
    }
    joblib.dump(payload, path, compress=3)


def save_baseline_artifact(model, path: Path, metadata: dict) -> None:
    save_regression_artifact(
        model,
        path,
        metadata,
        model_label=MODEL_LABEL,
        team_commit=TEAM_COMMIT,
    )


def load_regression_artifact(path: Path) -> dict:
    payload = joblib.load(path)
    required = {
        "artifact_format_version",
        "model_label",
        "target",
        "prediction_point",
        "feature_columns",
        "team_commit",
        "model",
        "metadata",
    }
    if not isinstance(payload, dict) or not required.issubset(payload):
        raise ValueError("Unrecognized or incomplete ADR artifact.")
    if payload["artifact_format_version"] != ARTIFACT_FORMAT_VERSION:
        raise ValueError("Unsupported artifact format version.")
    if tuple(payload["feature_columns"]) != FEATURES or payload["target"] != TARGET:
        raise ValueError("Artifact feature or target contract differs from this implementation.")
    check_is_fitted(payload["model"])
    return payload


def load_baseline_artifact(path: Path) -> dict:
    payload = load_regression_artifact(path)
    if payload["model_label"] != MODEL_LABEL:
        raise ValueError("Artifact is not the Milestone 1 OLS baseline.")
    return payload


def predict_frame(payload: dict, data: pd.DataFrame) -> np.ndarray:
    prepared = validate_inference_frame(data)
    predictions = np.asarray(payload["model"].predict(prepared), dtype=float).reshape(-1)
    if predictions.size != len(prepared) or not np.isfinite(predictions).all():
        raise ValueError("Artifact returned invalid predictions.")
    return predictions


def load_json_records(path: Path) -> pd.DataFrame:
    content = read_json(path)
    records = content if isinstance(content, list) else [content]
    if not all(isinstance(record, dict) for record in records):
        raise ValueError("Inference JSON must be an object or a list of objects.")
    return pd.DataFrame.from_records(records)
