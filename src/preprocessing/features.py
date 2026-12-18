"""Milestone 1 feature configuration for OLS, logistic regression and K-Means."""

PREDICTION_POINT = "Recorded pre-arrival booking snapshot (relative to day before arrival)"
CLUSTERING_OBJECTIVE = "Discover natural groups of full City Hotel bookings"

REGRESSION_TARGET = "ADR"
CLASSIFICATION_TARGET = "IsCanceled"

REGRESSION_NUMERIC_FEATURES = [
    "LeadTime",
    "StaysInWeekendNights",
    "StaysInWeekNights",
    "Adults",
    "Children",
    "Babies",
    "PreviousCancellations",
    "PreviousBookingsNotCanceled",
    "RequiredCarParkingSpaces",
    "TotalOfSpecialRequests",
]

REGRESSION_CATEGORICAL_FEATURES = [
    "ArrivalDateMonth",
    "Meal",
    "Country",
    "MarketSegment",
    "DistributionChannel",
    "IsRepeatedGuest",
    "ReservedRoomType",
    "Agent",
    "Company",
    "CustomerType",
]

# Keep independent copies so changes to one task do not affect the other.
CLASSIFICATION_NUMERIC_FEATURES = REGRESSION_NUMERIC_FEATURES.copy()
CLASSIFICATION_CATEGORICAL_FEATURES = REGRESSION_CATEGORICAL_FEATURES.copy()

HISTORICAL_NUMERIC_FEATURES = [
    "LeadTime",
    "StaysInWeekendNights",
    "StaysInWeekNights",
    "Adults",
    "Children",
    "PreviousCancellations",
    "BookingChanges",
    "ADR",
    "TotalOfSpecialRequests",
]

CLUSTERING_NUMERIC_FEATURES = [
    column for column in HISTORICAL_NUMERIC_FEATURES if column != REGRESSION_TARGET
]

CLUSTERING_CATEGORICAL_FEATURES = [
    "ArrivalDateMonth",
    "Meal",
    "Country",
    "MarketSegment",
    "DistributionChannel",
    "ReservedRoomType",
    "DepositType",
    "CustomerType",
]

REGRESSION_FEATURES = REGRESSION_NUMERIC_FEATURES + REGRESSION_CATEGORICAL_FEATURES
CLASSIFICATION_FEATURES = (
    CLASSIFICATION_NUMERIC_FEATURES + CLASSIFICATION_CATEGORICAL_FEATURES
)
CLUSTERING_FEATURES = CLUSTERING_NUMERIC_FEATURES + CLUSTERING_CATEGORICAL_FEATURES
