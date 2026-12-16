
from pathlib import Path
import sys
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import davies_bouldin_score, silhouette_score
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.preprocessing.datasets import load_clustering_data
from src.preprocessing.features import (
    CLUSTERING_NUMERIC_FEATURES,
    CLUSTERING_CATEGORICAL_FEATURES
)
from src.preprocessing.policies import apply_category_replacements

from src.clustering.config import (
    REMOVED_FEATURES, K_VALUES, RANDOM_STATE,
    N_INIT, SAMPLE_SIZE, TUNED_DIR
)

TUNED_DIR.mkdir(parents=True, exist_ok=True)

# Load data and remove selected features
data = load_clustering_data()
X = data["X"].drop(columns=REMOVED_FEATURES)
data = load_clustering_data()
X = data["X"].drop(columns=REMOVED_FEATURES)

X = X.drop(index=8455)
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

if not np.isfinite(X[numeric_features].to_numpy(dtype=float)).all():
    raise ValueError("Invalid numerical values")

preprocessor = ColumnTransformer([
    ("numeric", StandardScaler(), numeric_features),
    ("categorical", OneHotEncoder(handle_unknown="ignore"),
     categorical_features)
])

X_processed = preprocessor.fit_transform(X)

if hasattr(X_processed, "toarray"):
    X_dense = X_processed.toarray()
else:
    X_dense = X_processed

# Select the same evaluation sample
sample_ids = np.random.default_rng(RANDOM_STATE).choice(
    len(X), size=SAMPLE_SIZE, replace=False
)

print("Bookings:", len(X))
print("Selected features:", X.columns.tolist())
print("Number of features:", X.shape[1])

# K-Means tuning
results = []
best_silhouette = -1

for k in K_VALUES:

    model = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=N_INIT)

    start = perf_counter()
    labels = model.fit_predict(X_processed)
    fit_seconds = perf_counter() - start

    silhouette = silhouette_score(
        X_processed[sample_ids], labels[sample_ids]
    )

    davies_bouldin = davies_bouldin_score(X_dense, labels)

    results.append({
        "K": k,
        "Inertia": model.inertia_,
        "Silhouette": silhouette,
        "Davies_Bouldin": davies_bouldin,
        "SmallestCluster": np.bincount(labels).min(),
        "FitSeconds": round(fit_seconds, 2)
    })

    if silhouette > best_silhouette:
        best_silhouette = silhouette
        best_k = k
        best_labels = labels

    print(f"K={k}: Silhouette={silhouette:.4f}, DB={davies_bouldin:.4f}")

# Save results
comparison = pd.DataFrame(results)
comparison["BestSilhouette"] = comparison["K"] == best_k

comparison.to_csv(TUNED_DIR / "kmeans_tuning_results.csv", index=False)
comparison.to_excel(TUNED_DIR / "kmeans_tuning_results.xlsx", index=False)

pd.DataFrame({
    "RowId": X.index,
    "Cluster": best_labels
}).to_csv(TUNED_DIR / "kmeans_tuned_assignments.csv", index=False)

pd.DataFrame({
    "Feature": X.columns
}).to_csv(TUNED_DIR / "selected_features.csv", index=False)

# PCA visualization
pca = PCA(n_components=2, random_state=RANDOM_STATE)
X_pca = pca.fit_transform(X_dense)
outlier_index = X_pca[:, 0].argmax()

print("\nExtreme booking:")
print(X.iloc[outlier_index])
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
plt.title(f"K-Means Clustering (K={best_k})")
plt.legend()
plt.savefig(TUNED_DIR / "kmeans_tuned_pca_plot.png", dpi=150)
plt.xlim(-5, 10)
plt.ylim(-12, 6)
plt.close()

pd.DataFrame({
    "RowId": X.index,
    "Cluster": best_labels,
    "PC1": X_pca[:, 0],
    "PC2": X_pca[:, 1]
}).to_csv(TUNED_DIR / "kmeans_tuned_pca_points.csv", index=False)

print("Best K:", best_k)
print("Best Silhouette:", best_silhouette)
print("PC1 variance:", pca.explained_variance_ratio_[0])
print("PC2 variance:", pca.explained_variance_ratio_[1])
print("Total explained variance:", pca.explained_variance_ratio_.sum())
