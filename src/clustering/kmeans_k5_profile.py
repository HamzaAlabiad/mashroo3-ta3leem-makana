"""Describe the saved K=5 clusters using original booking values."""

from pathlib import Path
import sys

import pandas as pd

# Support direct execution by adding the project root to Python's import path.
if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.preprocessing.datasets import load_clustering_data
from src.preprocessing.features import (
    CLUSTERING_CATEGORICAL_FEATURES,
    HISTORICAL_NUMERIC_FEATURES,
)
from src.preprocessing.policies import apply_category_replacements


output_dir = Path(__file__).resolve().parents[2] / "outputs" / "clustering" / "E00_original_17_features"
X = load_clustering_data(include_adr=True)["X"]
assignments = pd.read_csv(output_dir / "tuned" / "kmeans_tuned_assignments.csv")

# Match each saved cluster number to the same original booking row.
if not X.index.equals(pd.Index(assignments["RowId"])):
    raise ValueError("Saved cluster assignments do not match the eligible bookings.")
if assignments["Cluster"].nunique() != 5:
    raise ValueError("The saved assignments are not from a K=5 run.")

# Use readable category names when interpreting the saved clusters.
bookings = apply_category_replacements(X)
bookings["Cluster"] = assignments["Cluster"].to_numpy()

# Show each cluster's size, numerical averages, and most common categories.
sizes = bookings.groupby("Cluster").size()
profile = pd.DataFrame({
    "Bookings": sizes,
    "PercentOfBookings": (100 * sizes / len(bookings)).round(2),
})
averages = bookings.groupby("Cluster")[HISTORICAL_NUMERIC_FEATURES].mean().round(2)
profile = profile.join(averages)
for feature in CLUSTERING_CATEGORICAL_FEATURES:
    profile[feature] = bookings.groupby("Cluster")[feature].agg(
        lambda values: values.value_counts().idxmax()
    )

# Keep category percentages so the most common value does not hide the others.
category_tables = []
for feature in CLUSTERING_CATEGORICAL_FEATURES:
    counts = bookings.groupby(["Cluster", feature]).size().reset_index(name="Bookings")
    # Percentages within each cluster remain comparable when cluster sizes differ.
    counts["PercentInCluster"] = (
        100 * counts["Bookings"] / counts.groupby("Cluster")["Bookings"].transform("sum")
    ).round(2)
    counts = counts.rename(columns={feature: "Category"})
    counts.insert(1, "Feature", feature)
    category_tables.append(counts)
categories = pd.concat(category_tables, ignore_index=True)
categories = categories.sort_values(
    ["Feature", "Cluster", "Bookings"], ascending=[True, True, False]
)

# Measure how much of each numerical feature's variation lies between clusters.
feature_results = []
for feature in HISTORICAL_NUMERIC_FEATURES:
    values = bookings[feature]
    overall_mean = values.mean()
    cluster_means = bookings.groupby("Cluster")[feature].mean()

    total_variation = ((values - overall_mean) ** 2).sum()
    between_variation = (sizes * (cluster_means - overall_mean) ** 2).sum()
    # A larger between-cluster share of total variation means stronger numeric separation.
    separation = between_variation / total_variation if total_variation else 0

    feature_results.append({
        "Feature": feature,
        "SeparationRatio": separation,
    })

feature_summary = pd.DataFrame(feature_results)
feature_summary = feature_summary.sort_values("SeparationRatio", ascending=False)

profile.to_csv(output_dir / "kmeans_k5_cluster_profile.csv")
categories.to_csv(output_dir / "kmeans_k5_category_percentages.csv", index=False)
feature_summary.to_csv(output_dir / "kmeans_feature_separation.csv", index=False)
with pd.ExcelWriter(output_dir / "kmeans_k5_profile.xlsx") as writer:
    profile.to_excel(writer, sheet_name="Cluster summary")
    categories.to_excel(writer, sheet_name="Category percentages", index=False)
    feature_summary.to_excel(writer, sheet_name="Numeric separation", index=False)
    detail = writer.sheets["Category percentages"]
    detail.auto_filter.ref = detail.dimensions
    detail.freeze_panes = "A2"
    for sheet in writer.sheets.values():
        for column in sheet.columns:
            sheet.column_dimensions[column[0].column_letter].width = 24

print("K=5 cluster profile:")
print(profile.to_string())
print("\nNumerical feature separation:")
print(feature_summary.to_string(index=False))
print(f"\nResults saved in: {output_dir}")
