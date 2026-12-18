import pandas as pd

from src.preprocessing.datasets import load_clustering_data
from src.preprocessing.features import (
    CLUSTERING_NUMERIC_FEATURES,
    CLUSTERING_CATEGORICAL_FEATURES
)
from src.preprocessing.policies import apply_category_replacements

from src.clustering.config import (
    REMOVED_FEATURES,
    EXCLUDED_BOOKINGS,
    NUMERIC_THRESHOLD,
    CATEGORICAL_THRESHOLD,
    OUTPUT_DIR as EXPERIMENT_OUTPUT_DIR
)


# Profile the selected tuned model.
PROFILE_STAGE = "tuned"
OUTPUT_DIR = EXPERIMENT_OUTPUT_DIR / "DBSCAN"

TUNED_DIR = OUTPUT_DIR / "tuned"

# Choose baseline or tuned assignments and the matching report folder.
if PROFILE_STAGE == "baseline":
    ASSIGNMENTS_FILE = OUTPUT_DIR / "baseline" / "baseline_assignments.csv"
    ANALYSIS_DIR = OUTPUT_DIR / "baseline" / "analysis"
else:
    ASSIGNMENTS_FILE = TUNED_DIR / "dbscan_tuned_assignments.csv"
    ANALYSIS_DIR = OUTPUT_DIR / "analysis"


# Load the same bookings and features used during tuning
X = load_clustering_data(include_adr=True)["X"]
adr = X["ADR"].copy()

X = X.drop(columns=REMOVED_FEATURES)
X = X.drop(index=EXCLUDED_BOOKINGS)

X = apply_category_replacements(X)

numeric_features = [
    feature for feature in CLUSTERING_NUMERIC_FEATURES
    if feature not in REMOVED_FEATURES
]

categorical_features = [
    feature for feature in CLUSTERING_CATEGORICAL_FEATURES
    if feature not in REMOVED_FEATURES
]


# Load saved cluster assignments
assignments = pd.read_csv(ASSIGNMENTS_FILE)

selected_features = pd.read_csv(
    TUNED_DIR / "selected_features.csv"
)

# Verify feature order and unique row IDs before joining labels to bookings.
if X.columns.tolist() != selected_features["Feature"].tolist():
    raise ValueError("Selected features do not match the tuning experiment")

if not assignments["RowId"].is_unique:
    raise ValueError("Duplicate booking assignments")

# Select exactly the sampled source bookings in saved assignment order.
bookings = X.loc[assignments["RowId"]].copy()

bookings["Cluster"] = assignments["Cluster"].to_numpy()
bookings["ADR"] = adr.loc[bookings.index].to_numpy()


# Summarize sizes, numeric means, and common categories before separating noise.
# Cluster profiles including noise
sizes = bookings.groupby("Cluster").size()

profile = pd.DataFrame({
    "Bookings": sizes,
    "PercentOfBookings": 100 * sizes / len(bookings)
})

profile = profile.join(
    bookings.groupby("Cluster")[numeric_features].mean()
)
profile["ADR"] = bookings.groupby("Cluster")["ADR"].mean()

for feature in categorical_features:
    profile[feature] = bookings.groupby("Cluster")[feature].agg(
        lambda values: values.value_counts().idxmax()
    )


# Report noise separately, then measure feature separation among real clusters.
# Separate noise from actual clusters
noise_profile = profile[profile.index == -1]

profile = profile[profile.index != -1]

bookings = bookings[bookings["Cluster"] != -1]

sizes = bookings.groupby("Cluster").size()


# Compare between-cluster variation with total variation; larger ratios show clearer separation.
# Numerical separation ratios
numeric_results = []

for feature in numeric_features:

    values = bookings[feature]
    overall_mean = values.mean()

    cluster_means = bookings.groupby("Cluster")[feature].mean()

    total_variation = ((values - overall_mean) ** 2).sum()

    between_variation = (
        sizes * (cluster_means - overall_mean) ** 2
    ).sum()

    # Use zero when a feature has no variation, avoiding division by zero.
    ratio = between_variation / total_variation if total_variation > 0 else 0

    numeric_results.append({
        "Feature": feature,
        "SeparationRatio": ratio,
        "Decision": "Retain" if ratio >= NUMERIC_THRESHOLD
                    else "Investigate removal"
    })

numeric_summary = pd.DataFrame(numeric_results)

numeric_summary = numeric_summary.sort_values(
    "SeparationRatio", ascending=False
)


# Compare each category's percentage across clusters to find distinguishing values.
# Categorical analysis
category_results = []
categorical_results = []

for feature in categorical_features:

    percentages = pd.crosstab(
        bookings["Cluster"],
        bookings[feature],
        normalize="index"
    ) * 100

    # The largest minus smallest cluster percentage measures category contrast.
    differences = percentages.max() - percentages.min()

    for category in percentages.columns:

        row = {
            "Feature": feature,
            "Category": category
        }

        for cluster in percentages.index:
            row[f"Cluster {cluster}"] = percentages.loc[cluster, category]

        row["Maximum"] = percentages[category].max()
        row["Minimum"] = percentages[category].min()
        row["Difference"] = differences[category]

        row["Decision"] = (
            "Relevant" if differences[category] >= CATEGORICAL_THRESHOLD
            else "Weak"
        )

        category_results.append(row)

    categorical_results.append({
        "Feature": feature,
        "MaxDifference": differences.max(),
        "RelevantCategories": (differences >= CATEGORICAL_THRESHOLD).sum(),
        "Decision": "Retain" if differences.max() >= CATEGORICAL_THRESHOLD
                    else "Investigate removal"
    })

category_details = pd.DataFrame(category_results)

categorical_summary = pd.DataFrame(categorical_results)

categorical_summary = categorical_summary.sort_values(
    "MaxDifference", ascending=False
)

relevant_categories = category_details[
    category_details["Decision"] == "Relevant"
]


# Save results
ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)

profile.round(2).to_csv(
    ANALYSIS_DIR / "cluster_profiles.csv"
)

noise_profile.round(2).to_csv(
    ANALYSIS_DIR / "noise_profile.csv"
)

numeric_summary.to_csv(
    ANALYSIS_DIR / "numerical_separation.csv", index=False
)

categorical_summary.to_csv(
    ANALYSIS_DIR / "categorical_summary.csv", index=False
)

category_details.round(2).to_csv(
    ANALYSIS_DIR / "category_details.csv", index=False
)

with pd.ExcelWriter(
    ANALYSIS_DIR / "cluster_analysis.xlsx", engine="openpyxl"
) as writer:

    profile.round(2).to_excel(
        writer, sheet_name="Cluster Profiles"
    )

    noise_profile.round(2).to_excel(
        writer, sheet_name="Noise Profile"
    )

    numeric_summary.round(4).to_excel(
        writer, sheet_name="Numerical Separation", index=False
    )

    categorical_summary.round(2).to_excel(
        writer, sheet_name="Categorical Summary", index=False
    )

    category_details.round(2).to_excel(
        writer, sheet_name="Category Details", index=False
    )

    relevant_categories.round(2).to_excel(
        writer, sheet_name="Relevant Categories", index=False
    )


# Display results
print("Total bookings:", len(assignments))
print("Clustered bookings:", len(bookings))
print("Noise bookings:", len(assignments) - len(bookings))
print("Number of clusters:", len(sizes))

print("\nCluster profiles:")
print(profile.round(2).to_string())

print("\nNoise profile:")
print(noise_profile.round(2).to_string())

print("\nNumerical separation:")
print(numeric_summary.to_string(index=False))

print("\nCategorical summary:")
print(categorical_summary.to_string(index=False))

print("\nResults saved in:", ANALYSIS_DIR)
