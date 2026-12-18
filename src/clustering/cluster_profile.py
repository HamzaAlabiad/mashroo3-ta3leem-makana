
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
    TUNED_DIR,
    ANALYSIS_DIR
)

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
assignments = pd.read_csv(
    TUNED_DIR / "kmeans_tuned_assignments.csv"
)

selected_features = pd.read_csv(
    TUNED_DIR / "selected_features.csv"
)

# Check feature order and row IDs before attaching saved labels to source bookings.
if X.columns.tolist() != selected_features["Feature"].tolist():
    raise ValueError("Selected features do not match the tuning experiment")

if not X.index.equals(pd.Index(assignments["RowId"])):
    raise ValueError("Booking rows do not match the saved assignments")

bookings = X.copy()
bookings["Cluster"] = assignments["Cluster"].to_numpy()
bookings["ADR"] = adr.loc[bookings.index]

# Describe each cluster with its size, numeric means, and most frequent categories.
# Cluster profiles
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
    # The mode gives a simple representative category for each cluster.
    profile[feature] = bookings.groupby("Cluster")[feature].agg(
        lambda values: values.value_counts().idxmax()
    )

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

        row = {"Feature": feature, "Category": category}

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

print("Number of clusters:", len(sizes))
print("\nNumerical separation:")
print(numeric_summary.to_string(index=False))

print("\nCategorical summary:")
print(categorical_summary.to_string(index=False))

print("\nResults saved in:", ANALYSIS_DIR)
