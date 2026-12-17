from time import perf_counter

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from scipy.cluster.hierarchy import dendrogram
from sklearn.cluster import AgglomerativeClustering
from sklearn.decomposition import PCA
from sklearn.metrics import davies_bouldin_score, silhouette_score
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

from src.preprocessing.datasets import load_clustering_data
from src.preprocessing.features import (
    CLUSTERING_NUMERIC_FEATURES,
    CLUSTERING_CATEGORICAL_FEATURES
)
from src.preprocessing.policies import apply_category_replacements

from src.clustering.config import (
    REMOVED_FEATURES, EXCLUDED_BOOKINGS,
    RANDOM_STATE, SAMPLE_SIZE, PROJECT_ROOT
)


TUNED_DIR = (
    PROJECT_ROOT / "outputs" / "clustering"
    / "Agglomerative_12_features" / "tuned"
)

TUNED_DIR.mkdir(parents=True, exist_ok=True)


# Load data and remove selected features
data = load_clustering_data()

X = data["X"].drop(columns=REMOVED_FEATURES)
X = X.drop(index=EXCLUDED_BOOKINGS)

numeric_features = [
    feature for feature in CLUSTERING_NUMERIC_FEATURES
    if feature not in REMOVED_FEATURES
]

categorical_features = [
    feature for feature in CLUSTERING_CATEGORICAL_FEATURES
    if feature not in REMOVED_FEATURES
]


# Scale numerical features and encode categorical features
X = apply_category_replacements(X)

# Standardize numeric values and one-hot encode categories before distance-based clustering.
preprocessor = ColumnTransformer([
    ("numeric", StandardScaler(), numeric_features),
    ("categorical", OneHotEncoder(handle_unknown="ignore"),
     categorical_features)
])

X_processed = preprocessor.fit_transform(X)


# Select the sample
sample_ids = np.random.default_rng(RANDOM_STATE).choice(
    len(X), size=SAMPLE_SIZE, replace=False
)

X_sample = X_processed[sample_ids]

# Convert sparse one-hot output to the dense array required by these later steps.
if hasattr(X_sample, "toarray"):
    X_sample = X_sample.toarray()

print("Bookings:", len(X_sample))
print("Selected features:", X.columns.tolist())
print("Number of features:", X.shape[1])


# Agglomerative tuning
results = []
best_silhouette = -1

# Require every chosen cluster to contain at least 1% of the sample.
minimum_cluster_size = SAMPLE_SIZE * 0.01

for k in range(2, 8):

    for linkage in ["ward", "single", "complete", "average"]:

        for metric in ["euclidean", "manhattan"]:

            # Ward linkage only supports Euclidean distance, so skip the invalid pair.
            if linkage == "ward" and metric == "manhattan":
                continue

            model = AgglomerativeClustering(
                n_clusters=k,
                linkage=linkage,
                metric=metric,
                # Retain merge distances and the full tree for the dendrogram later.
                compute_distances=True,
                compute_full_tree=True
            )

            start = perf_counter()

            labels = model.fit_predict(X_sample)

            fit_seconds = perf_counter() - start

            silhouette = silhouette_score(X_sample, labels)

            davies_bouldin = davies_bouldin_score(X_sample, labels)

            smallest_cluster = np.bincount(labels).min()

            results.append({
                "K": k,
                "Linkage": linkage,
                "Metric": metric,
                "Silhouette": silhouette,
                "Davies_Bouldin": davies_bouldin,
                "SmallestCluster": smallest_cluster,
                "FitSeconds": round(fit_seconds, 2)
            })

            # Select the highest silhouette among configurations with sufficiently large clusters.
            if (
                silhouette > best_silhouette
                and smallest_cluster >= minimum_cluster_size
            ):

                best_silhouette = silhouette
                best_davies_bouldin = davies_bouldin
                best_k = k
                best_linkage = linkage
                best_metric = metric
                best_labels = labels
                best_model = model

            print(
                f"K={k}, Linkage={linkage}, Metric={metric}: "
                f"Silhouette={silhouette:.4f}, "
                f"DB={davies_bouldin:.4f}",
                flush=True
            )


# Save results
comparison = pd.DataFrame(results)

comparison["Eligible"] = (
    comparison["SmallestCluster"] >= minimum_cluster_size
)

if not comparison["Eligible"].any():
    raise ValueError("No configuration satisfies the minimum cluster size")

comparison["SelectedConfiguration"] = (
    (comparison["K"] == best_k)
    & (comparison["Linkage"] == best_linkage)
    & (comparison["Metric"] == best_metric)
)

comparison.to_csv(
    TUNED_DIR / "agglomerative_tuning_results.csv", index=False
)

comparison.to_excel(
    TUNED_DIR / "agglomerative_tuning_results.xlsx", index=False
)

pd.DataFrame({
    "RowId": X.index[sample_ids],
    "Cluster": best_labels
}).to_csv(
    TUNED_DIR / "agglomerative_tuned_assignments.csv", index=False
)

pd.DataFrame({
    "Feature": X.columns
}).to_csv(
    TUNED_DIR / "selected_features.csv", index=False
)


# PCA reduces the processed features to two axes for plotting, not model fitting.
# PCA visualization
pca = PCA(n_components=2, random_state=RANDOM_STATE)

X_pca = pca.fit_transform(X_sample)

for cluster in range(best_k):

    plt.scatter(
        X_pca[best_labels == cluster, 0],
        X_pca[best_labels == cluster, 1],
        label=f"Cluster {cluster}",
        s=5,
        alpha=0.4
    )

plt.xlabel("PC1")
plt.ylabel("PC2")
plt.title(f"Agglomerative Clustering (K={best_k})")
plt.legend()

plt.savefig(
    TUNED_DIR / "agglomerative_tuned_pca_plot.png", dpi=150
)

plt.close()

pd.DataFrame({
    "RowId": X.index[sample_ids],
    "Cluster": best_labels,
    "PC1": X_pca[:, 0],
    "PC2": X_pca[:, 1]
}).to_csv(
    TUNED_DIR / "agglomerative_tuned_pca_points.csv", index=False
)


# A leaf represents one booking; an internal node contains both child groups.
# Count bookings in each merged cluster
counts = np.zeros(len(best_model.children_))

n_samples = len(X_sample)

for i, children in enumerate(best_model.children_):

    for child in children:

        if child < n_samples:
            counts[i] += 1
        else:
            counts[i] += counts[child - n_samples]


# SciPy's dendrogram needs child IDs, merge distances, and group sizes together.
# Prepare the linkage matrix
linkage_matrix = np.column_stack([
    best_model.children_,
    best_model.distances_,
    counts
])


# Dendrogram visualization
lower_distance = best_model.distances_[-best_k]
upper_distance = best_model.distances_[-best_k + 1]

# Place the cut between the final merges that separate the selected number of clusters.
cut_height = (lower_distance + upper_distance) / 2

plt.figure(figsize=(12, 6))

dendrogram(
    linkage_matrix,
    truncate_mode="lastp",
    p=30,
    color_threshold=cut_height
)

if lower_distance < upper_distance:

    plt.axhline(
        y=cut_height,
        color="red",
        linestyle="--",
        label=f"K={best_k} cut"
    )

    plt.legend()

plt.xlabel("Merged booking groups")
plt.ylabel("Linkage distance")

plt.title(
    f"Agglomerative Dendrogram "
    f"({best_linkage}, {best_metric}, K={best_k})"
)

plt.tight_layout()

plt.savefig(
    TUNED_DIR / "agglomerative_dendrogram.png", dpi=150
)

plt.close()


# Store the fitted tree and PCA so saved results can be inspected later.
# Save artifacts
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts" / "clustering"
ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

joblib.dump(best_model, ARTIFACTS_DIR / "agglomerative_model.joblib")
joblib.dump(pca, ARTIFACTS_DIR / "agglomerative_pca.joblib")


# Display best configuration
print("\nBest K:", best_k)
print("Best linkage:", best_linkage)
print("Best metric:", best_metric)
print("Best Silhouette:", best_silhouette)
print("Davies-Bouldin:", best_davies_bouldin)
print("Cluster sizes:", np.bincount(best_labels))

print("PC1 variance:", pca.explained_variance_ratio_[0])
print("PC2 variance:", pca.explained_variance_ratio_[1])
print("Total explained variance:", pca.explained_variance_ratio_.sum())

print("Results saved in:", TUNED_DIR)
print("Artifacts saved in:", ARTIFACTS_DIR)