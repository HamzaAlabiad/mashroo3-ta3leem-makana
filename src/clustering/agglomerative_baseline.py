from time import perf_counter

import numpy as np
import pandas as pd

from sklearn.cluster import AgglomerativeClustering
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
    REMOVED_FEATURES,
    EXCLUDED_BOOKINGS,
    RANDOM_STATE,
    SAMPLE_SIZE,
    PROJECT_ROOT
)


# Load the same selected features as K-Means E04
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

X = apply_category_replacements(X)


# Scale and encode the data
# Standardize numeric values and one-hot encode categories before distance-based clustering.
preprocessor = ColumnTransformer([
    ("numeric", StandardScaler(), numeric_features),
    ("categorical", OneHotEncoder(handle_unknown="ignore"),
     categorical_features)
])

X_processed = preprocessor.fit_transform(X)


# Select the same 5000 bookings used for K-Means evaluation
sample_ids = np.random.default_rng(RANDOM_STATE).choice(
    len(X), size=SAMPLE_SIZE, replace=False
)

X_sample = X_processed[sample_ids]

# Convert sparse one-hot output to the dense array required by these later steps.
if hasattr(X_sample, "toarray"):
    X_sample = X_sample.toarray()


# Ward linkage merges groups to limit within-cluster variance; K=2 gives a baseline.
# Agglomerative baseline
model = AgglomerativeClustering(
    n_clusters=2,
    linkage="ward",
    metric="euclidean"
)

start = perf_counter()

labels = model.fit_predict(X_sample)

fit_seconds = perf_counter() - start


# Silhouette rewards separation; Davies-Bouldin is better when lower.
# Evaluation
silhouette = silhouette_score(X_sample, labels)
davies_bouldin = davies_bouldin_score(X_sample, labels)


# Save results
output_dir = (
    PROJECT_ROOT / "outputs" / "clustering"
    / "Agglomerative_12_features" / "baseline"
)

output_dir.mkdir(parents=True, exist_ok=True)

results = pd.DataFrame([{
    "Algorithm": "Agglomerative",
    "K": 2,
    "Linkage": "ward",
    "Metric": "euclidean",
    "Bookings": len(X_sample),
    "Silhouette": silhouette,
    "Davies_Bouldin": davies_bouldin,
    "SmallestCluster": np.bincount(labels).min(),
    "FitSeconds": round(fit_seconds, 2)
}])

results.to_csv(output_dir / "baseline_metrics.csv", index=False)

# Save original row IDs so sample labels can be matched to bookings later.
pd.DataFrame({
    "RowId": X.index[sample_ids],
    "Cluster": labels
}).to_csv(output_dir / "baseline_assignments.csv", index=False)


# Display results
print("Selected features:", X.columns.tolist())
print("Number of features:", X.shape[1])
print("Sample size:", len(X_sample))
print("Cluster sizes:", np.bincount(labels))
print("Silhouette:", silhouette)
print("Davies-Bouldin:", davies_bouldin)
print("Fit seconds:", fit_seconds)