"""Task inputs from the original H2 rows and Hamza's saved split membership."""

import csv
import hashlib
import json
from pathlib import Path

import pandas as pd

from src.data.load_data import load_h2
from .features import (
    CLASSIFICATION_FEATURES,
    CLASSIFICATION_TARGET,
    HISTORICAL_NUMERIC_FEATURES,
    CLUSTERING_NUMERIC_FEATURES,
    CLUSTERING_CATEGORICAL_FEATURES,
    REGRESSION_FEATURES,
    REGRESSION_TARGET,
)
from .pipelines import (
    make_classification_preprocessor,
    make_clustering_preprocessor,
    make_regression_preprocessor,
)
from .policies import prepare_task_rows


# Accepted source/split pair from this committed version. CSV line endings may differ.
SAVED_DATA_REVISION = "75cd0a708c5b4e65184f18ac6e865a23ef974a4b"
SAVED_CSV_SIGNATURES = {
    "data/H2.csv": "86476d983fdc14855054f2a24a5f5fe45b3afbd0c649fb167127c061cc8a249d",
    "data/split_membership.csv": "54b4b85e33b649722730709c320b6892500d8240c93315fe635062e29a925070",
}


def _csv_signature(stream):
    digest = hashlib.sha256()
    for row in csv.reader(stream):
        cells = [cell.strip() for cell in row]
        digest.update(json.dumps(cells, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()


def _verify_saved_files(project_folder):
    for relative_path, expected in SAVED_CSV_SIGNATURES.items():
        with (project_folder / relative_path).open(encoding="utf-8-sig", newline="") as stream:
            actual = _csv_signature(stream)
        if actual != expected:
            raise ValueError(
                f"{relative_path} differs from accepted data version {SAVED_DATA_REVISION[:7]}. "
                "Use the matching source/split pair; do not regenerate splits automatically."
            )


def _validate_membership(membership, row_count):
    if membership.columns.tolist() != ["RowId", "DuplicateGroup", "Split"]:
        raise ValueError("Saved split columns do not match the expected schema.")
    if (membership.isna().any().any()
            or not pd.api.types.is_integer_dtype(membership.RowId.dtype)
            or not pd.api.types.is_integer_dtype(membership.DuplicateGroup.dtype)):
        raise ValueError("Saved split IDs must be integers with no missing fields.")
    if (len(membership) != row_count or not membership.RowId.is_unique
            or set(membership.RowId) != set(range(row_count))):
        raise ValueError("Saved split must cover each original source RowId exactly once.")
    if set(membership.Split) != {"train", "validation", "test"}:
        raise ValueError("Saved split must contain train, validation and test partitions.")
    if membership.groupby("DuplicateGroup").Split.nunique().max() != 1:
        raise ValueError("A saved duplicate group crosses partitions.")


def _load_source_and_membership():
    project_folder = Path(__file__).resolve().parents[2]
    _verify_saved_files(project_folder)
    data = load_h2()
    data.index.name = "RowId"
    split_path = project_folder / "data" / "split_membership.csv"
    membership = pd.read_csv(split_path)
    _validate_membership(membership, len(data))
    return data, membership.set_index("RowId")


def _source_ids(data):
    return pd.Series(data.index.to_numpy(), index=data.index, dtype="int64")


def _supervised_configuration(task):
    if task == "regression":
        columns, target = REGRESSION_FEATURES, REGRESSION_TARGET
        factory = make_regression_preprocessor
    elif task == "classification":
        columns, target = CLASSIFICATION_FEATURES, CLASSIFICATION_TARGET
        factory = make_classification_preprocessor
    else:
        raise ValueError("Supervised task must be regression or classification.")
    return columns, target, factory


def _prepare_supervised_partition(data, membership, task, partition, columns, target):
    partition_rows = data.loc[membership.index[membership.Split.eq(partition)]]
    selected, audit = prepare_task_rows(partition_rows, task, _source_ids(partition_rows))
    if selected.empty:
        raise ValueError(f"No eligible {task} rows in {partition}.")
    values = pd.to_numeric(selected[target], errors="raise")
    return {
        "X_" + partition: selected[columns].copy(),
        "y_" + partition: values.astype(float if task == "regression" else int),
        "groups_" + partition: membership.loc[selected.index, "DuplicateGroup"].copy(),
        "audit_" + partition: audit,
    }


def load_supervised_data(task):
    """Return train/validation X, y, audits and a fresh unfitted preprocessor."""
    columns, target, factory = _supervised_configuration(task)

    data, membership = _load_source_and_membership()
    result = {"preprocessor": factory()}
    for partition in ["train", "validation"]:
        result.update(
            _prepare_supervised_partition(
                data, membership, task, partition, columns, target,
            )
        )
    return result


def load_supervised_test_data(task):
    """Explicitly load the held-out final partition after model selection is frozen."""
    columns, target, _ = _supervised_configuration(task)
    data, membership = _load_source_and_membership()
    return _prepare_supervised_partition(
        data, membership, task, "test", columns, target,
    )


def load_clustering_data(*, include_adr=False):
    """Return eligible full-H2 analysis inputs, audit and an unfitted preprocessor."""
    data, _ = _load_source_and_membership()
    selected, audit = prepare_task_rows(data, "clustering", _source_ids(data))
    if selected.empty:
        raise ValueError("No eligible clustering records.")
    numeric = HISTORICAL_NUMERIC_FEATURES if include_adr else CLUSTERING_NUMERIC_FEATURES
    return {
        "X": selected[numeric + CLUSTERING_CATEGORICAL_FEATURES].copy(),
        "audit": audit,
        "preprocessor": make_clustering_preprocessor(numeric),
    }
