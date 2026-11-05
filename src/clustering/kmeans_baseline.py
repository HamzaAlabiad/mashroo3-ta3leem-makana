
from src.preprocessing.datasets import load_clustering_data
from sklearn.cluster import KMeans
import numpy as np


# ==========================================
# STEP 1: LOAD THE DATASET
# ==========================================

data = load_clustering_data()

X = data["X"]

print("Dataset shape:", X.shape)

print("\nSelected features:")
print(X.columns.tolist())

print("\nFirst 5 bookings:")
print(X.head())


# ==========================================
# STEP 2: PREPROCESS THE DATA
# ==========================================

preprocessor = data["preprocessor"]

X_processed = preprocessor.fit_transform(X)

print("\nOriginal dataset shape:", X.shape)
print("Processed dataset shape:", X_processed.shape)

print("\nFirst 3 processed bookings:")

if hasattr(X_processed, "toarray"):
    print(X_processed[:3].toarray())
else:
    print(X_processed[:3])


# ==========================================
# STEP 3: CREATE THE K-MEANS MODEL
# ==========================================

kmeans = KMeans(
    n_clusters=3,
    random_state=42,
    n_init=10
)


# ==========================================
# STEP 4: TRAIN K-MEANS
# ==========================================

labels = kmeans.fit_predict(X_processed)

print("\nK-Means training completed!")


# ==========================================
# STEP 5: DISPLAY CLUSTER SIZES
# ==========================================

cluster_ids, counts = np.unique(
    labels,
    return_counts=True
)

print("\nCluster sizes:")

for cluster_id, count in zip(cluster_ids, counts):
    print(f"Cluster {cluster_id}: {count} bookings")


# ==========================================
# STEP 6: DISPLAY INERTIA
# ==========================================

print("\nInertia:", round(kmeans.inertia_, 2))

# ==========================================
# STEP 7: INTERPRET THE CLUSTERS
# ==========================================

# Create a copy of the original selected features
X_clusters = X.copy()

# Add the cluster assigned to each booking
X_clusters["Cluster"] = labels

# Calculate average characteristics per cluster
numeric_features = [
    "Adults",
    "Children",
    "Babies",
    "StaysInWeekNights",
    "StaysInWeekendNights"
]

cluster_profile = X_clusters.groupby("Cluster")[
    numeric_features
].mean()

print("\nAverage characteristics of each cluster:")
print(cluster_profile.round(2).to_string())

# Find the most common reserved room type
room_types = X_clusters.groupby("Cluster")[
    "ReservedRoomType"
].agg(lambda x: x.value_counts().idxmax())

print("\nMost common room type in each cluster:")
print(room_types.to_string())

# ==========================================
# STEP 8: EVALUATE K-MEANS
# ==========================================

from sklearn.metrics import silhouette_score, davies_bouldin_score

# Convert to a dense array if needed
if hasattr(X_processed, "toarray"):
    X_eval = X_processed.toarray()
else:
    X_eval = X_processed

# Calculate Silhouette Score
silhouette = silhouette_score(
    X_eval,
    labels,
    sample_size=1500,
    random_state=42
)

# Calculate Davies-Bouldin Index
db_index = davies_bouldin_score(
    X_eval,
    labels
)

print("\nK-Means Evaluation Results:")
print("Silhouette Score:", round(silhouette, 4))
print("Davies-Bouldin Index:", round(db_index, 4))



# STEP 9: Room type distribution per cluster

room_distribution = (
    X_clusters.groupby("Cluster")["ReservedRoomType"]
    .value_counts(normalize=True)
    .mul(100)
    .round(2)
)

print("\nRoom type percentages per cluster:")
print(room_distribution.to_string())

# ==========================================
# STEP 10: SAVE BASELINE RESULTS
# ==========================================

from pathlib import Path
import pandas as pd

# Create output directory
output_dir = Path("outputs/clustering")
output_dir.mkdir(parents=True, exist_ok=True)

# Save average cluster characteristics
cluster_profile.to_csv(
    output_dir / "kmeans_cluster_profiles.csv"
)

# Save room type distribution
room_distribution.rename("Percentage").to_csv(
    output_dir / "kmeans_room_distribution.csv"
)

# Save evaluation metrics
results = pd.DataFrame([{
    "Algorithm": "K-Means",
    "K": 3,
    "Bookings": len(X),
    "Inertia": kmeans.inertia_,
    "Silhouette": silhouette,
    "Silhouette_Sample_Size": 1500,
    "Davies_Bouldin": db_index
}])

results.to_csv(
    output_dir / "kmeans_baseline_metrics.csv",
    index=False
)

print("\nBaseline results saved successfully!")
