from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.cluster import DBSCAN
from sklearn.neighbors import NearestNeighbors
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.metrics import silhouette_score, davies_bouldin_score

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


# Load data
X = load_clustering_data()["X"]

X = X.drop(columns=REMOVED_FEATURES)
X = X.drop(index=EXCLUDED_BOOKINGS)

X = apply_category_replacements(X)

numeric_features = [
    f for f in CLUSTERING_NUMERIC_FEATURES
    if f not in REMOVED_FEATURES
]

categorical_features = [
    f for f in CLUSTERING_CATEGORICAL_FEATURES
    if f not in REMOVED_FEATURES
]


# Scale and encode
# Standardize numeric values and one-hot encode categories before distance-based clustering.
preprocessor = ColumnTransformer([
    ("numeric", StandardScaler(), numeric_features),
    ("categorical", OneHotEncoder(handle_unknown="ignore"),
     categorical_features)
])

X_processed = preprocessor.fit_transform(X)


# Select the same 5000 bookings
sample_ids = np.random.default_rng(RANDOM_STATE).choice(
    len(X), size=SAMPLE_SIZE, replace=False
)

X_sample = X_processed[sample_ids]

# Convert sparse one-hot output to the dense array required by these later steps.
if hasattr(X_sample, "toarray"):
    X_sample = X_sample.toarray()


# eps is the neighbor radius; min_samples is the density needed for a core point.
# DBSCAN baseline
model = DBSCAN(
    eps=0.5,
    min_samples=5,
    metric="euclidean"
)

start = perf_counter()

labels = model.fit_predict(X_sample)

fit_seconds = perf_counter() - start


# DBSCAN marks bookings outside dense groups with label -1 (noise).
# Cluster sizes and noise
clusters, sizes = np.unique(
    labels[labels != -1], return_counts=True
)

number_of_clusters = len(clusters)

noise = (labels == -1).sum()

noise_percentage = 100 * noise / len(X_sample)


# Scores describe formed clusters, so remove noise and require at least two clusters.
# Evaluate without noise
valid = labels != -1

X_clustered = X_sample[valid]
cluster_labels = labels[valid]

silhouette = np.nan
db = np.nan

if 2 <= number_of_clusters < len(cluster_labels):

    silhouette = silhouette_score(X_clustered, cluster_labels)

    db = davies_bouldin_score(X_clustered, cluster_labels)


# Save results
output_dir = (
    PROJECT_ROOT / "outputs" / "clustering"
    / "DBSCAN_12_features" / "baseline"
)

output_dir.mkdir(parents=True, exist_ok=True)

results = pd.DataFrame([{
    "Algorithm": "DBSCAN",
    "Epsilon": 0.5,
    "MinSamples": 5,
    "Bookings": len(X_sample),
    "Clusters": number_of_clusters,
    "NoisePoints": noise,
    "NoisePercentage": noise_percentage,
    "Silhouette": silhouette,
    "Davies_Bouldin": db,
    "EvaluationBookings": len(cluster_labels),
    "FitSeconds": round(fit_seconds, 2)
}])

results.to_csv(
    output_dir / "baseline_metrics.csv",
    index=False
)

pd.DataFrame({
    "RowId": X.index[sample_ids],
    "Cluster": labels
}).to_csv(
    output_dir / "baseline_assignments.csv",
    index=False
)


# Sorted neighbor distances help show possible eps values where the curve bends.
# K-distance graph
neighbors = NearestNeighbors(
    n_neighbors=20,
    metric="euclidean"
)

neighbors.fit(X_sample)

distances, indices = neighbors.kneighbors(X_sample)

for min_samples in [5, 10, 15, 20]:

    # Use the distance to each candidate min_samples-th neighbor for comparison.
    k_distances = np.sort(
        distances[:, min_samples - 1]
    )

    plt.plot(
        k_distances,
        label=f"MinSamples={min_samples}"
    )

plt.xlabel("Sorted bookings")
plt.ylabel("Neighbor distance")
plt.title("DBSCAN K-Distance Graph")
plt.legend()
plt.tight_layout()

plt.savefig(
    output_dir / "dbscan_k_distance.png",
    dpi=150
)

plt.close()


# Display results
print(results.to_string(index=False))
print("Cluster sizes:", sizes)
print("Results saved in:", output_dir)