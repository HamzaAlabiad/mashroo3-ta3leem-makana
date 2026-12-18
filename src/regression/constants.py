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

# SHA-256 of the original CSVs with LF line endings. The team loader separately
# verifies normalized CSV content signatures before returning any rows.
EXPECTED_FILE_SHA256 = {
    "data/H2.csv": "5107090ffdc5585a9e18299801e9d85c3b459c235542882183a502a73ef63c4d",
    "data/split_membership.csv": "aff0813c1419bb844cce41f37f99a76853dad057a13966dc08400a39ef9537d6",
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
