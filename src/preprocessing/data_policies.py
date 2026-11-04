"""Agreed data-quality rules for Milestone 1 preprocessing."""

# Learn replacement values from training data for supervised models.
NUMERIC_MISSING_STRATEGIES = {
    "Children": "median",
}

CATEGORY_REPLACEMENTS = {
    "Country": {"NULL": "Unknown"},
    "Agent": {"NULL": "Not applicable"},
    "Company": {"NULL": "Not applicable"},
}

UNVERIFIED_EXTREME_ACTION = "retain_and_flag"
ZERO_ADR_ACTION = "retain"

# Supervised baselines keep zero-guest and zero-night booking records.
# Missing targets are not imputed; classification labels must be 0 or 1.
REGRESSION_REQUIRE_RECORDED_TARGET = True
CLASSIFICATION_VALID_TARGETS = [0, 1]
SUPERVISED_ZERO_GUESTS_ACTION = "retain"
SUPERVISED_ZERO_NIGHTS_ACTION = "retain"

# Clustering eligibility uses observed counts before any input imputation.
CLUSTERING_GUEST_COLUMNS = ["Adults", "Children", "Babies"]
CLUSTERING_NIGHT_COLUMNS = ["StaysInWeekNights", "StaysInWeekendNights"]
CLUSTERING_MIN_TOTAL_GUESTS = 1
CLUSTERING_MIN_TOTAL_NIGHTS = 1
CLUSTERING_REQUIRE_COMPLETE_COUNTS = True
CLUSTERING_ELIGIBILITY_STAGE = "before_imputation"
CLUSTERING_INCOMPLETE_COUNTS_ACTION = "exclude_with_reason"

# Known training cases from Hamza's saved EDA, not a general detection threshold.
# Keys are source RowIds; these flags are for review, not model inputs.
TRAINING_REVIEW_FLAGS = {
    8455: "ADR is 5400; unusually high price, not a confirmed error.",
    6559: "Babies is 10 with 2 adults; unusual count, not a confirmed error.",
    38596: "Babies is 9 with 1 adult; unusual count, not a confirmed error.",
}
