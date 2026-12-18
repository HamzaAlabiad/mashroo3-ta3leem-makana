"""Compare the selected E05 models on matched booking IDs."""

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.metrics import adjusted_rand_score, davies_bouldin_score, silhouette_score
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.clustering.config import EXCLUDED_BOOKINGS, OUTPUT_DIR, REMOVED_FEATURES
from src.preprocessing.datasets import load_clustering_data
from src.preprocessing.features import CLUSTERING_CATEGORICAL_FEATURES, CLUSTERING_NUMERIC_FEATURES
from src.preprocessing.policies import apply_category_replacements


comparison_dir = OUTPUT_DIR / "comparison"
comparison_dir.mkdir(parents=True, exist_ok=True)

paths = {
    "KMeans": OUTPUT_DIR / "KMeans" / "tuned" / "kmeans_tuned_assignments.csv",
    "Agglomerative": OUTPUT_DIR / "Agglomerative" / "tuned" / "agglomerative_tuned_assignments.csv",
    "DBSCAN": OUTPUT_DIR / "DBSCAN" / "tuned" / "dbscan_tuned_assignments.csv",
}
assignments = {}
for algorithm, path in paths.items():
    table = pd.read_csv(path)
    if not table["RowId"].is_unique:
        raise ValueError(f"Duplicate {algorithm} booking assignments")
    assignments[algorithm] = table.rename(columns={"Cluster": algorithm})

comparison = assignments["Agglomerative"].merge(
    assignments["DBSCAN"], on="RowId", validate="one_to_one"
).merge(assignments["KMeans"], on="RowId", validate="one_to_one")
if len(comparison) != len(assignments["Agglomerative"]) or len(comparison) != len(assignments["DBSCAN"]):
    raise ValueError("Booking samples do not match")

valid = comparison.loc[comparison["DBSCAN"] != -1].copy()
if valid.empty:
    raise ValueError("DBSCAN assigned no bookings to clusters")

pairs = [("KMeans", "Agglomerative"), ("KMeans", "DBSCAN"), ("Agglomerative", "DBSCAN")]
contingencies = {
    f"{left} vs {right}": pd.crosstab(comparison[left], comparison[right], margins=True)
    for left, right in pairs
}
ari = pd.DataFrame([
    {"Comparison": f"{left} vs {right}", "ARI": adjusted_rand_score(valid[left], valid[right]),
     "EvaluationBookings": len(valid), "Population": "Matched sample excluding DBSCAN noise"}
    for left, right in pairs
])

X = load_clustering_data()["X"].drop(columns=REMOVED_FEATURES)
X = apply_category_replacements(X.drop(index=EXCLUDED_BOOKINGS))
numeric = [f for f in CLUSTERING_NUMERIC_FEATURES if f not in REMOVED_FEATURES]
categorical = [f for f in CLUSTERING_CATEGORICAL_FEATURES if f not in REMOVED_FEATURES]
preprocessor = ColumnTransformer([
    ("numeric", StandardScaler(), numeric),
    ("categorical", OneHotEncoder(handle_unknown="ignore"), categorical),
])
preprocessor.fit(X)
processed = preprocessor.transform(X.loc[valid["RowId"]])
if hasattr(processed, "toarray"):
    processed = processed.toarray()

performance_rows = []
size_rows = []
for algorithm in paths:
    labels = valid[algorithm]
    full_labels = comparison[algorithm]
    counts = full_labels.value_counts().sort_index()
    noise_count = int((full_labels == -1).sum())
    for cluster, count in counts.items():
        size_rows.append({"Algorithm": algorithm, "Cluster": cluster, "Bookings": count,
                          "PopulationBookings": len(comparison), "Population": "Matched 5000 booking sample"})
    performance_rows.append({
        "Algorithm": algorithm,
        "Bookings": len(valid),
        "Clusters": labels.nunique(),
        "Silhouette": silhouette_score(processed, labels),
        "Davies_Bouldin": davies_bouldin_score(processed, labels),
        "SmallestCluster": labels.value_counts().min(),
        "LargestCluster": labels.value_counts().max(),
        "NoisePoints": noise_count,
        "NoisePercentage": 100 * noise_count / len(comparison),
        "NoisePopulationBookings": len(comparison),
        "EvaluationPopulation": "Matched sample excluding DBSCAN noise",
        "FeatureSpace": "E05 11 features",
    })
performance = pd.DataFrame(performance_rows)
cluster_sizes = pd.DataFrame(size_rows)

comparison.to_csv(comparison_dir / "cluster_assignments_comparison.csv", index=False)
ari.to_csv(comparison_dir / "ari_results.csv", index=False)
performance.to_csv(comparison_dir / "performance_comparison.csv", index=False)
cluster_sizes.to_csv(comparison_dir / "cluster_sizes.csv", index=False)
with pd.ExcelWriter(comparison_dir / "clustering_comparison.xlsx", engine="openpyxl") as writer:
    comparison.to_excel(writer, sheet_name="Assignments", index=False)
    for name, table in contingencies.items():
        table.to_excel(writer, sheet_name=name)
    ari.to_excel(writer, sheet_name="ARI", index=False)
    performance.to_excel(writer, sheet_name="Performance", index=False)
    cluster_sizes.to_excel(writer, sheet_name="Cluster Sizes", index=False)

print(f"Matched bookings: {len(comparison)}; non-noise evaluation bookings: {len(valid)}")
print(performance.round(4).to_string(index=False))
print(f"Results saved in: {comparison_dir}")
