"""Describe clustering candidates before choosing features or training a model."""

from pathlib import Path

import pandas as pd
from sklearn.preprocessing import MinMaxScaler

from src.data.load_data import load_h2
from src.preprocessing.policies import apply_category_replacements, prepare_task_rows


# These are candidates for investigation, not approved model inputs.
NUMERIC_CANDIDATES = [
    "LeadTime",
    "StaysInWeekendNights",
    "StaysInWeekNights",
    "Adults",
    "Children",
    "Babies",
    "PreviousCancellations",
    "PreviousBookingsNotCanceled",
    "BookingChanges",
    "DaysInWaitingList",
    "ADR",
    "RequiredCarParkingSpaces",
    "TotalOfSpecialRequests",
]

CATEGORICAL_CANDIDATES = [
    "ArrivalDateMonth",
    "Meal",
    "Country",
    "MarketSegment",
    "DistributionChannel",
    "IsRepeatedGuest",
    "ReservedRoomType",
    "AssignedRoomType",
    "DepositType",
    "CustomerType",
]


# Use the team's verified H2 loader and existing clustering row-quality rules.
source = load_h2()
eligible, audit = prepare_task_rows(source, "clustering")
candidates = eligible[NUMERIC_CANDIDATES + CATEGORICAL_CANDIDATES].copy()
candidates = apply_category_replacements(candidates)

# Put numerical columns on a 0-to-1 scale for an additional variance comparison.
normalized = MinMaxScaler().fit_transform(candidates[NUMERIC_CANDIDATES])
# Scaled variance lets us compare numerical features with different units.
normalized_variance = pd.DataFrame(
    normalized, columns=NUMERIC_CANDIDATES
).var()

# Record missingness, dominant values, and spread to spot weak numeric candidates.
numeric_rows = []
for feature in NUMERIC_CANDIDATES:
    values = candidates[feature].dropna()
    counts = values.value_counts()
    numeric_rows.append({
        "Feature": feature,
        "Missing": int(candidates[feature].isna().sum()),
        "MostCommonValue": counts.index[0],
        "MostCommonPercent": round(100 * counts.iloc[0] / len(values), 2),
        "Variance": round(values.var(), 3),
        "MinMaxVariance": round(normalized_variance[feature], 6),
    })

# Dominant-category percentages reveal columns with little variation.
categorical_rows = []
for feature in CATEGORICAL_CANDIDATES:
    values = candidates[feature].dropna()
    counts = values.value_counts()
    categorical_rows.append({
        "Feature": feature,
        "Missing": int(candidates[feature].isna().sum()),
        "MostCommonCategory": counts.index[0],
        "MostCommonPercent": round(100 * counts.iloc[0] / len(values), 2),
    })

output_dir = Path(__file__).resolve().parents[2] / "outputs" / "clustering"
output_dir.mkdir(parents=True, exist_ok=True)
pd.DataFrame(numeric_rows).to_csv(output_dir / "feature_numeric_summary.csv", index=False)
pd.DataFrame(categorical_rows).to_csv(output_dir / "feature_categorical_summary.csv", index=False)

# The two room columns may repeat the same information for many bookings.
same_room_percent = (
    candidates["ReservedRoomType"] == candidates["AssignedRoomType"]
).mean() * 100

print(f"Source bookings: {len(source):,}")
print(f"Eligible bookings: {len(candidates):,}")
print(f"Excluded by existing clustering row rules: {(~audit['included']).sum():,}")
print(f"Investigated candidates: {len(NUMERIC_CANDIDATES)} numerical, "
      f"{len(CATEGORICAL_CANDIDATES)} categorical")
print(f"Reserved and assigned room types match: {same_room_percent:.2f}%")
print("\nVariance after min-max scaling (all 13 original numerical candidates):")
print(normalized_variance.sort_values())
print(f"Summaries saved in: {output_dir}")
