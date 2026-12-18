"""Frozen experiment and provenance constants."""

from pathlib import Path

from src.preprocessing.features import (
    PREDICTION_POINT,
    REGRESSION_CATEGORICAL_FEATURES,
    REGRESSION_FEATURES,
    REGRESSION_NUMERIC_FEATURES,
    REGRESSION_TARGET,
)

TARGET = REGRESSION_TARGET
MODEL_LABEL = "Milestone 1 OLS baseline"
TEAM_REPOSITORY = "https://github.com/HamzaAlabiad/mashroo3-ta3leem-makana"
TEAM_COMMIT = "d4a4394545f0fdaa4ea017656c7acd22d384b950"

# Byte-level hashes of the copied, verified files. The team loader separately
# verifies normalized CSV content signatures before returning any rows.
EXPECTED_FILE_SHA256 = {
    "data/H2.csv": "6796f5b9b2b9e7281662b29730fc2880f8e614107d0d14d09be2ede1a6e605a4",
    "data/split_membership.csv": "a7acc79faa6bd24a06d572c2c2797fe2119c1c2fdcc04e91f6d9fae20f348226",
}

NUMERIC_FEATURES = tuple(REGRESSION_NUMERIC_FEATURES)
CATEGORICAL_FEATURES = tuple(REGRESSION_CATEGORICAL_FEATURES)
FEATURES = tuple(REGRESSION_FEATURES)

EXCLUDED_LEAKAGE_OR_LATER_FEATURES = (
    "IsCanceled",
    "ReservationStatus",
    "ReservationStatusDate",
    "AssignedRoomType",
    "BookingChanges",
    "DepositType",
    "DaysInWaitingList",
)

SAFE_BUT_DEFERRED_CALENDAR_FEATURES = (
    "ArrivalDateYear",
    "ArrivalDateWeekNumber",
    "ArrivalDateDayOfMonth",
)

MODEL_NAMES = ("ridge", "random_forest", "hist_gradient_boosting")
MODEL_LABELS = {
    "ridge": "Ridge",
    "random_forest": "Random Forest",
    "hist_gradient_boosting": "HistGradientBoosting",
}
DISPLAY_NAMES = {"ols": "OLS reference", **MODEL_LABELS}
BASELINE_PARAMETERS = {
    "ridge": {"alpha": 1.0, "solver": "lsqr"},
    "random_forest": {
        "n_estimators": 100,
        "max_depth": None,
        "min_samples_leaf": 1,
        "max_features": 1.0,
        "max_samples": None,
    },
    "hist_gradient_boosting": {
        "learning_rate": 0.1,
        "max_iter": 100,
        "max_leaf_nodes": 31,
        "min_samples_leaf": 20,
        "l2_regularization": 0.0,
    },
}

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MILESTONE2_OUTPUT_ROOT = PROJECT_ROOT / "outputs" / "regression"
MILESTONE2_VALIDATION_RESULTS_PATH = MILESTONE2_OUTPUT_ROOT / "milestone2_validation_results.json"
MILESTONE2_PCA_RESULTS_PATH = MILESTONE2_OUTPUT_ROOT / "milestone2_pca_results.json"
MILESTONE2_FINAL_RESULTS_PATH = MILESTONE2_OUTPUT_ROOT / "milestone2_final_results.json"
MILESTONE2_ARTIFACT_PATH = PROJECT_ROOT / "outputs" / "artifacts" / "milestone2_final_pipeline.joblib"
MILESTONE2_EXAMPLE_PATH = PROJECT_ROOT / "outputs" / "artifacts" / "milestone2_inference_example.json"
