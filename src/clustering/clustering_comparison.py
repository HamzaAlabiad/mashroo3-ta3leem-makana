import pandas as pd

from sklearn.metrics import (
    adjusted_rand_score,
    silhouette_score,
    davies_bouldin_score
)
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

from src.preprocessing.datasets import load_clustering_data
from src.preprocessing.features import (
    CLUSTERING_NUMERIC_FEATURES,
    CLUSTERING_CATEGORICAL_FEATURES
)
from src.preprocessing.policies import apply_category_replacements

from src.clustering.config import (
    PROJECT_ROOT,
    REMOVED_FEATURES,
    EXCLUDED_BOOKINGS
)


# Output directories
CLUSTERING_DIR = PROJECT_ROOT / "outputs" / "clustering"

COMPARISON_DIR = CLUSTERING_DIR / "comparison"

COMPARISON_DIR.mkdir(parents=True, exist_ok=True)


# Load K-Means assignments
kmeans = pd.read_csv(
    CLUSTERING_DIR / "E04_reduced_12_features"
    / "tuned" / "kmeans_tuned_assignments.csv"
)

kmeans = kmeans.rename(columns={"Cluster": "KMeans"})


# Load Agglomerative assignments
agglomerative = pd.read_csv(
    CLUSTERING_DIR / "Agglomerative_12_features"
    / "tuned" / "agglomerative_tuned_assignments.csv"
)

agglomerative = agglomerative.rename(
    columns={"Cluster": "Agglomerative"}
)


# Load DBSCAN assignments
dbscan = pd.read_csv(
    CLUSTERING_DIR / "DBSCAN_12_features"
    / "tuned" / "dbscan_tuned_assignments.csv"
)

dbscan = dbscan.rename(columns={"Cluster": "DBSCAN"})


# Use one-to-one row ID joins so labels from all models refer to the same booking.
# Match bookings using RowId
comparison = agglomerative.merge(
    dbscan, on="RowId", validate="one_to_one"
)

comparison = comparison.merge(
    kmeans, on="RowId", validate="one_to_one"
)

if len(comparison) != len(agglomerative) or len(comparison) != len(dbscan):
    raise ValueError("Booking samples do not match")

print("Matched bookings:", len(comparison))


# Cross-tabulations show how each pair of methods splits the matched bookings.
# Contingency tables
kmeans_agglomerative = pd.crosstab(
    comparison["KMeans"],
    comparison["Agglomerative"],
    margins=True
)

kmeans_dbscan = pd.crosstab(
    comparison["KMeans"],
    comparison["DBSCAN"],
    margins=True
)

agglomerative_dbscan = pd.crosstab(
    comparison["Agglomerative"],
    comparison["DBSCAN"],
    margins=True
)


# Compare all algorithms on the same bookings that DBSCAN assigned to clusters.
# Exclude DBSCAN noise
valid = comparison[comparison["DBSCAN"] != -1]

print("Bookings used for evaluation:", len(valid))
print("Excluded noise bookings:", len(comparison) - len(valid))


# ARI compares cluster membership despite different label numbers; 1 means identical groupings.
# Adjusted Rand Index
ari_results = pd.DataFrame([
    {
        "Comparison": "KMeans vs Agglomerative",
        "ARI": adjusted_rand_score(
            valid["KMeans"], valid["Agglomerative"]
        )
    },
    {
        "Comparison": "KMeans vs DBSCAN",
        "ARI": adjusted_rand_score(
            valid["KMeans"], valid["DBSCAN"]
        )
    },
    {
        "Comparison": "Agglomerative vs DBSCAN",
        "ARI": adjusted_rand_score(
            valid["Agglomerative"], valid["DBSCAN"]
        )
    }
])


# Load the same features used during clustering
X = load_clustering_data()["X"]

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


# Fit scaling and encoding on the original feature set before scoring the shared sample.
# Reproduce the original preprocessing
preprocessor = ColumnTransformer([
    ("numeric", StandardScaler(), numeric_features),
    ("categorical", OneHotEncoder(handle_unknown="ignore"),
     categorical_features)
])

preprocessor.fit(X)


# Select the same non-noise bookings
X_sample = X.loc[valid["RowId"]]

X_processed = preprocessor.transform(X_sample)

if hasattr(X_processed, "toarray"):
    X_processed = X_processed.toarray()


# Compute silhouette and Davies-Bouldin on identical processed rows for a fair comparison.
# Compare clustering performance
performance_results = []

for algorithm in ["KMeans", "Agglomerative", "DBSCAN"]:

    labels = valid[algorithm]

    silhouette = silhouette_score(
        X_processed, labels
    )

    davies_bouldin = davies_bouldin_score(
        X_processed, labels
    )

    sizes = labels.value_counts()

    performance_results.append({
        "Algorithm": algorithm,
        "Bookings": len(labels),
        "Clusters": labels.nunique(),
        "Silhouette": silhouette,
        "Davies_Bouldin": davies_bouldin,
        "SmallestCluster": sizes.min(),
        "LargestCluster": sizes.max()
    })

performance = pd.DataFrame(performance_results)


# Save results
comparison.to_csv(
    COMPARISON_DIR / "cluster_assignments_comparison.csv",
    index=False
)

ari_results.to_csv(
    COMPARISON_DIR / "ari_results.csv",
    index=False
)

performance.to_csv(
    COMPARISON_DIR / "performance_comparison.csv",
    index=False
)


with pd.ExcelWriter(
    COMPARISON_DIR / "clustering_comparison.xlsx",
    engine="openpyxl"
) as writer:

    comparison.to_excel(
        writer, sheet_name="Assignments", index=False
    )

    kmeans_agglomerative.to_excel(
        writer, sheet_name="KMeans vs Agglomerative"
    )

    kmeans_dbscan.to_excel(
        writer, sheet_name="KMeans vs DBSCAN"
    )

    agglomerative_dbscan.to_excel(
        writer, sheet_name="Agglomerative vs DBSCAN"
    )

    ari_results.to_excel(
        writer, sheet_name="ARI", index=False
    )

    performance.to_excel(
        writer, sheet_name="Performance", index=False
    )


# Display results
print("\nK-Means vs Agglomerative:")
print(kmeans_agglomerative)

print("\nK-Means vs DBSCAN:")
print(kmeans_dbscan)

print("\nAgglomerative vs DBSCAN:")
print(agglomerative_dbscan)

print("\nAdjusted Rand Index:")
print(ari_results.round(4).to_string(index=False))

print("\nClustering performance comparison:")
print(performance.round(4).to_string(index=False))

print("\nResults saved in:", COMPARISON_DIR)