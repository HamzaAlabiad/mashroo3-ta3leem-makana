import pandas as pd

from src.preprocessing.datasets import load_clustering_data
from src.preprocessing.features import HISTORICAL_NUMERIC_FEATURES
from src.preprocessing.policies import apply_category_replacements

from src.clustering.config import (
    REMOVED_INPUTS, EXCLUDED_BOOKINGS, PROJECT_ROOT
)


# Use the same reduced features and excluded row as the agglomerative experiment.
# Load data
X = load_clustering_data(include_adr=True)["X"]

X = X.drop(columns=REMOVED_INPUTS, index=EXCLUDED_BOOKINGS)
X = apply_category_replacements(X)

numeric = [f for f in X.columns if f in HISTORICAL_NUMERIC_FEATURES]
categorical = [f for f in X.columns if f not in numeric]


# Retrieve the actual sample
folder = PROJECT_ROOT / "outputs/clustering/Agglomerative_12_features"

assignments = pd.read_csv(
    folder / "tuned/agglomerative_tuned_assignments.csv"
)

# Saved RowId values recover the exact bookings used during tuning.
sample = X.loc[assignments["RowId"]]


# Compare means and spread to see whether the sample resembles all eligible bookings.
# Compare numerical features
numerical_results = pd.DataFrame({
    "FullMean": X[numeric].mean(),
    "SampleMean": sample[numeric].mean(),
    "FullSTD": X[numeric].std(),
    "SampleSTD": sample[numeric].std()
})


# Compare categorical features
results = []

for feature in categorical:

    full = X[feature].value_counts(normalize=True) * 100
    sampled = sample[feature].value_counts(normalize=True) * 100

    # Measure the largest change in category percentage across full and sampled data.
    difference = full.subtract(sampled, fill_value=0).abs()

    results.append({
        "Feature": feature,
        "MaxDifference": difference.max()
    })

categorical_results = pd.DataFrame(results)


# Save results
with pd.ExcelWriter(folder / "analysis/sampling_analysis.xlsx") as writer:

    numerical_results.round(3).to_excel(
        writer, sheet_name="Numerical"
    )

    categorical_results.round(3).to_excel(
        writer, sheet_name="Categorical", index=False
    )

print(numerical_results.round(3))
print(categorical_results.round(3))