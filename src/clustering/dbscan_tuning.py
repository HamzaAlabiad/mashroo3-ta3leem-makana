from time import perf_counter

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.cluster import DBSCAN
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
    / "DBSCAN_12_features" / "tuned"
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


# eps controls neighbor radius; min_samples controls the density needed to form a cluster.
# Hyperparameter search space
eps_values = [
    1.0, 1.25, 1.5, 1.75, 2.0,
    2.25, 2.5, 2.75, 3.0, 3.25
]

min_samples_values = [5, 10, 15, 20]

# Limit tiny clusters and excessive noise when choosing a useful configuration.
minimum_cluster_size = SAMPLE_SIZE * 0.01
maximum_noise_percentage = 20


# DBSCAN tuning
results = []

best_silhouette = -1
best_davies_bouldin = np.inf
best_index = None

for eps in eps_values:

    for min_samples in min_samples_values:

        model = DBSCAN(
            eps=eps,
            min_samples=min_samples,
            metric="euclidean"
        )

        start = perf_counter()

        labels = model.fit_predict(X_sample)

        fit_seconds = perf_counter() - start


        # Exclude noise points
        # Label -1 means noise; score only bookings assigned to real clusters.
        valid = labels != -1

        X_clustered = X_sample[valid]
        cluster_labels = labels[valid]


        # Calculate cluster sizes and noise
        clusters, sizes = np.unique(
            cluster_labels, return_counts=True
        )

        number_of_clusters = len(clusters)

        noise_points = np.sum(labels == -1)

        noise_percentage = noise_points / len(X_sample) * 100

        smallest_cluster = sizes.min() if len(sizes) > 0 else 0


        # Calculate evaluation metrics
        silhouette = np.nan
        davies_bouldin = np.nan

        # Silhouette and Davies-Bouldin need at least two nonempty clusters.
        if 2 <= number_of_clusters < len(cluster_labels):

            silhouette = silhouette_score(
                X_clustered, cluster_labels
            )

            davies_bouldin = davies_bouldin_score(
                X_clustered, cluster_labels
            )


        # Check selection conditions
        # Accept 2 to 7 clusters, at least 1% per cluster, and no more than 20% noise.
        eligible = (
            2 <= number_of_clusters <= 7
            and smallest_cluster >= minimum_cluster_size
            and noise_percentage <= maximum_noise_percentage
            and not np.isnan(silhouette)
        )


        # Store results
        results.append({
            "Epsilon": eps,
            "MinSamples": min_samples,
            "Metric": "euclidean",
            "Clusters": number_of_clusters,
            "NoisePoints": noise_points,
            "NoisePercentage": noise_percentage,
            "Silhouette": silhouette,
            "Davies_Bouldin": davies_bouldin,
            "SmallestCluster": smallest_cluster,
            "EvaluationBookings": len(cluster_labels),
            "FitSeconds": round(fit_seconds, 2),
            "Eligible": eligible
        })


        # Select the best configuration
        # Prefer higher silhouette; use lower Davies-Bouldin to break an exact tie.
        if eligible and (
            silhouette > best_silhouette
            or (
                silhouette == best_silhouette
                and davies_bouldin < best_davies_bouldin
            )
        ):

            best_silhouette = silhouette
            best_davies_bouldin = davies_bouldin
            best_eps = eps
            best_min_samples = min_samples
            best_labels = labels
            best_k = number_of_clusters
            best_noise_percentage = noise_percentage
            best_index = len(results) - 1
            best_model = model

        print(
            f"Eps={eps}, MinSamples={min_samples}: "
            f"Clusters={number_of_clusters}, "
            f"Noise={noise_percentage:.2f}%, "
            f"Silhouette={silhouette:.4f}, "
            f"DB={davies_bouldin:.4f}",
            flush=True
        )


# Save tuning results
comparison = pd.DataFrame(results)

comparison["SelectedConfiguration"] = (
    comparison.index == best_index
)

comparison.to_csv(
    TUNED_DIR / "dbscan_tuning_results.csv", index=False
)

comparison.to_excel(
    TUNED_DIR / "dbscan_tuning_results.xlsx", index=False
)

# Keep the search table even when no candidate meets the selection rules.
if best_index is None:
    raise SystemExit(
        "No configuration satisfies the selection conditions."
        "\nTuning results have been saved."
    )


# Save cluster assignments
pd.DataFrame({
    "RowId": X.index[sample_ids],
    "Cluster": best_labels
}).to_csv(
    TUNED_DIR / "dbscan_tuned_assignments.csv", index=False
)


# Save selected features
pd.DataFrame({
    "Feature": X.columns
}).to_csv(
    TUNED_DIR / "selected_features.csv", index=False
)


# PCA makes a two-dimensional display; DBSCAN was fitted on the full processed sample.
# PCA visualization
pca = PCA(n_components=2, random_state=RANDOM_STATE)

X_pca = pca.fit_transform(X_sample)


# Plot noise points
plt.scatter(
    X_pca[best_labels == -1, 0],
    X_pca[best_labels == -1, 1],
    label="Noise",
    color="gray",
    s=5,
    alpha=0.3
)


# Plot clusters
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
plt.title(
    f"DBSCAN (Eps={best_eps}, MinSamples={best_min_samples})"
)
plt.legend()
plt.tight_layout()

plt.savefig(
    TUNED_DIR / "dbscan_tuned_pca_plot.png", dpi=150
)

plt.close()


# Save PCA points
pd.DataFrame({
    "RowId": X.index[sample_ids],
    "Cluster": best_labels,
    "PC1": X_pca[:, 0],
    "PC2": X_pca[:, 1]
}).to_csv(
    TUNED_DIR / "dbscan_tuned_pca_points.csv", index=False
)


# Save the selected model and fitted PCA for later inspection.
# Save artifacts
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts" / "clustering"
ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

joblib.dump(best_model, ARTIFACTS_DIR / "dbscan_model.joblib")
joblib.dump(pca, ARTIFACTS_DIR / "dbscan_pca.joblib")


# Display best configuration
print("\nBest Epsilon:", best_eps)
print("Best MinSamples:", best_min_samples)
print("Number of clusters:", best_k)
print("Best Silhouette:", best_silhouette)
print("Davies-Bouldin:", best_davies_bouldin)
print("Noise percentage:", best_noise_percentage)

print(
    "Cluster sizes:",
    np.bincount(best_labels[best_labels != -1])
)

print("PC1 variance:", pca.explained_variance_ratio_[0])
print("PC2 variance:", pca.explained_variance_ratio_[1])
print("Total explained variance:", pca.explained_variance_ratio_.sum())

print("Results saved in:", TUNED_DIR)
print("Artifacts saved in:", ARTIFACTS_DIR)