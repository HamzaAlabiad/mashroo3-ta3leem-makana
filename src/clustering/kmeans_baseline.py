"""Run one untuned K-Means baseline on the selected booking features."""

from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.metrics import davies_bouldin_score, silhouette_score
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.preprocessing.datasets import load_clustering_data
from src.preprocessing.features import (
    CLUSTERING_CATEGORICAL_FEATURES,
    CLUSTERING_NUMERIC_FEATURES,
)
from src.preprocessing.policies import apply_category_replacements
from src.clustering.config import (
    EXCLUDED_BOOKINGS, REMOVED_FEATURES, RANDOM_STATE, N_INIT, SAMPLE_SIZE,
    OUTPUT_DIR,
)


X = load_clustering_data()["X"].drop(columns=REMOVED_FEATURES)
X = X.drop(index=EXCLUDED_BOOKINGS)
X = apply_category_replacements(X)
numeric_features = [f for f in CLUSTERING_NUMERIC_FEATURES if f not in REMOVED_FEATURES]
categorical_features = [f for f in CLUSTERING_CATEGORICAL_FEATURES if f not in REMOVED_FEATURES]
preprocessor = ColumnTransformer([
    ("numeric", StandardScaler(), numeric_features),
    ("categorical", OneHotEncoder(handle_unknown="ignore"), categorical_features),
])
processed = preprocessor.fit_transform(X)

# K=2 is the smallest useful number of clusters; we will compare other K values later.
kmeans = KMeans(n_clusters=2, random_state=RANDOM_STATE, n_init=N_INIT)
start = perf_counter()
labels = kmeans.fit_predict(processed)
fit_seconds = perf_counter() - start

# A fixed random seed makes this sample reproducible across runs.
# Silhouette compares pairs of bookings, so use a larger fixed sample.
sample_ids = np.random.default_rng(RANDOM_STATE).choice(len(X), size=SAMPLE_SIZE, replace=False)
silhouette = silhouette_score(processed[sample_ids], labels[sample_ids])

# Lower Davies-Bouldin scores indicate more compact, separated clusters.
# Davies-Bouldin is cheaper, so evaluate all eligible bookings.
if hasattr(processed, "toarray"):
    dense_processed = processed.toarray()
else:
    dense_processed = processed
davies_bouldin = davies_bouldin_score(dense_processed, labels)

# Interpret clusters using the original, understandable booking values.
bookings = X.copy()
bookings["Cluster"] = labels
sizes = bookings.groupby("Cluster").size().rename("Bookings")
averages = bookings.groupby("Cluster")[numeric_features].mean().round(2)
profile = pd.concat([sizes, averages], axis=1)
for feature in categorical_features:
    profile[feature] = bookings.groupby("Cluster")[feature].agg(
        lambda values: values.value_counts().idxmax()
    )
# Normalize by cluster to compare room-type percentages despite different cluster sizes.
room_percent = pd.crosstab(
    bookings["Cluster"], bookings["ReservedRoomType"], normalize="index"
).mul(100).round(2)

output_dir = OUTPUT_DIR / "KMeans" / "baseline"
output_dir.mkdir(parents=True, exist_ok=True)
profile.to_csv(output_dir / "kmeans_cluster_profiles.csv")
room_percent.to_csv(output_dir / "kmeans_room_distribution.csv")
# Keep original row IDs alongside labels for later booking-level analysis.
pd.DataFrame({"RowId": X.index, "Cluster": labels}).to_csv(
    output_dir / "kmeans_baseline_assignments.csv", index=False
)
pd.DataFrame([{
    "Algorithm": "K-Means",
    "K": 2,
    "Bookings": len(X),
    "Inertia": kmeans.inertia_,
    "Silhouette": silhouette,
    "Davies_Bouldin": davies_bouldin,
    "SilhouetteSampleSize": len(sample_ids),
    "DaviesBouldinBookings": len(X),
    "FitSeconds": round(fit_seconds, 2),
}]).to_csv(output_dir / "kmeans_baseline_metrics.csv", index=False)

print(f"Eligible bookings: {len(X):,}")
print(f"Selected features: {X.shape[1]}")
print(f"Processed columns: {processed.shape[1]}")
print("\nCluster profiles (numerical averages and most common categories):")
print(profile.to_string())
print(f"\nInertia: {kmeans.inertia_:.2f}")
print(f"Silhouette ({len(sample_ids)} bookings): {silhouette:.4f}")
print(f"Davies-Bouldin ({len(X)} bookings): {davies_bouldin:.4f}")
print(f"K-Means fit time: {fit_seconds:.2f} seconds")
print(f"\nResults saved in: {output_dir}")
