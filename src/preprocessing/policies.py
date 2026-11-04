"""Apply fixed category rules and select task rows without changing source data."""

import numpy as np
import pandas as pd
from sklearn.preprocessing import FunctionTransformer

from . import data_policies as rules
from .features import CLASSIFICATION_TARGET, REGRESSION_TARGET


def apply_category_replacements(data):
    """Return a copy, replacing configured labels in columns that are present."""
    if not isinstance(data, pd.DataFrame) or not data.columns.is_unique:
        raise ValueError("Category preparation requires a DataFrame with unique columns.")
    prepared = data.copy()
    for column, replacements in rules.CATEGORY_REPLACEMENTS.items():
        if column in prepared.columns:
            prepared[column] = prepared[column].replace(replacements)
    return prepared


def make_category_replacement_transformer():
    return FunctionTransformer(
        apply_category_replacements,
        feature_names_out="one-to-one",
    )


def prepare_task_rows(data, task, source_row_ids=None):
    """Return (eligible copy, audit), keeping input order and index.

    Source IDs must be explicitly supplied from the verified original data.
    An ordinary DataFrame index alone never activates source-specific flags.
    """
    if task not in {"regression", "classification", "clustering"}:
        raise ValueError("Task must be regression, classification or clustering.")
    if not isinstance(data, pd.DataFrame):
        raise ValueError("Row preparation requires a DataFrame.")
    if not data.index.is_unique or not data.columns.is_unique:
        raise ValueError("Row preparation requires unique indices and columns.")

    audit = pd.DataFrame(index=data.index)
    audit["source_row_id"] = pd.Series(pd.NA, index=data.index, dtype="Int64")
    audit["exclusion_reason"] = ""
    audit["review_flag"] = ""
    if source_row_ids is not None:
        if isinstance(source_row_ids, pd.Series):
            ids = source_row_ids.copy()
            if not ids.index.equals(data.index):
                raise ValueError("Source IDs must have the same index and order as the data.")
        else:
            ids = pd.Series(source_row_ids, index=data.index)
        if (ids.isna().any() or not ids.is_unique
                or not pd.api.types.is_integer_dtype(ids.dtype) or ids.lt(0).any()):
            raise ValueError("Source IDs must be unique, nonmissing, nonnegative integers.")
        audit["source_row_id"] = ids.astype("Int64")
        audit["review_flag"] = ids.map(rules.TRAINING_REVIEW_FLAGS).fillna("")

    reasons = {}
    if task == "regression":
        target = pd.to_numeric(data[REGRESSION_TARGET], errors="coerce")
        values = target.to_numpy(dtype=float, na_value=np.nan)
        reasons["missing_or_invalid_ADR"] = pd.Series(~np.isfinite(values), index=data.index)
    elif task == "classification":
        target = pd.to_numeric(data[CLASSIFICATION_TARGET], errors="coerce")
        reasons["missing_or_invalid_IsCanceled"] = ~target.isin(rules.CLASSIFICATION_VALID_TARGETS)
    else:
        guest_counts = data[rules.CLUSTERING_GUEST_COLUMNS].apply(pd.to_numeric, errors="raise")
        night_counts = data[rules.CLUSTERING_NIGHT_COLUMNS].apply(pd.to_numeric, errors="raise")
        known_guests = pd.Series(
            np.isfinite(guest_counts.to_numpy(dtype=float, na_value=np.nan)).all(axis=1),
            index=data.index,
        )
        known_nights = pd.Series(
            np.isfinite(night_counts.to_numpy(dtype=float, na_value=np.nan)).all(axis=1),
            index=data.index,
        )
        guests = guest_counts.sum(axis=1, min_count=len(rules.CLUSTERING_GUEST_COLUMNS))
        nights = night_counts.sum(axis=1, min_count=len(rules.CLUSTERING_NIGHT_COLUMNS))
        reasons["unknown_guest_total"] = ~known_guests
        reasons["unknown_night_total"] = ~known_nights
        reasons["guest_total_below_minimum"] = known_guests & guests.lt(
            rules.CLUSTERING_MIN_TOTAL_GUESTS,
        ).fillna(False)
        reasons["night_total_below_minimum"] = known_nights & nights.lt(
            rules.CLUSTERING_MIN_TOTAL_NIGHTS,
        ).fillna(False)

    for reason, mask in reasons.items():
        audit.loc[mask, "exclusion_reason"] += reason + "; "
    audit["exclusion_reason"] = audit["exclusion_reason"].str.rstrip("; ")
    audit["included"] = audit["exclusion_reason"].eq("")
    return data.loc[audit["included"]].copy(), audit
