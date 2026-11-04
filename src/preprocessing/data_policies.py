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

# Known training cases from Hamza's saved EDA, not a general detection threshold.
# Keys are source RowIds; these flags are for review, not model inputs.
TRAINING_REVIEW_FLAGS = {
    8455: "ADR is 5400; unusually high price, not a confirmed error.",
    6559: "Babies is 10 with 2 adults; unusual count, not a confirmed error.",
    38596: "Babies is 9 with 1 adult; unusual count, not a confirmed error.",
}
