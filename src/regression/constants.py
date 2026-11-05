"""Frozen experiment and provenance constants."""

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
