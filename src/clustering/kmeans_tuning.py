from pathlib import Path
import sys
from time import perf_counter

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import davies_bouldin_score, silhouette_score
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

# Allow direct execution by adding the project root to Python's import path.
if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.preprocessing.datasets import load_clustering_data
from src.preprocessing.features import (
    CLUSTERING_NUMERIC_FEATURES,
    CLUSTERING_CATEGORICAL_FEATURES
)
from src.preprocessing.policies import apply_category_replacements

from src.clustering.config import (
    REMOVED_FEATURES,
    EXCLUDED_BOOKINGS,
    K_VALUES,
    RANDOM_STATE,
    N_INIT,
    SAMPLE_SIZE,
    TUNED_DIR,
    PROJECT_ROOT
)


# Output directories
TUNED_DIR.mkdir(parents=True, exist_ok=True)

ARTIFACTS_DIR = PROJECT_ROOT / "artifacts" / "clustering"

ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)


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

# Stop if a numerical input is missing or infinite; clustering needs valid distances.
if not np.isfinite(X[numeric_features].to_numpy(dtype=float)).all():
    raise ValueError("Invalid numerical values")

preprocessor = ColumnTransformer([
    ("numeric", StandardScaler(), numeric_features),
    ("categorical", OneHotEncoder(handle_unknown="ignore"),
     categorical_features)
])

X_processed = preprocessor.fit_transform(X)

# Davies-Bouldin and PCA use a dense matrix when one-hot encoding returns sparse data.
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


# Fit each K on all bookings; compare K values using the same sampled silhouette rows.
# K-Means tuning
results = []

best_silhouette = -1

for k in K_VALUES:

    model = KMeans(
        n_clusters=k,
        random_state=RANDOM_STATE,
        n_init=N_INIT
    )

    start = perf_counter()

    labels = model.fit_predict(X_processed)

    fit_seconds = perf_counter() - start

    silhouette = silhouette_score(
        X_processed[sample_ids], labels[sample_ids]
    )

    # Davies-Bouldin uses all bookings; lower values mean tighter, better separated clusters.
    davies_bouldin = davies_bouldin_score(
        X_dense, labels
    )

    results.append({
        "K": k,
        "Inertia": model.inertia_,
        "Silhouette": silhouette,
        "Davies_Bouldin": davies_bouldin,
        "SmallestCluster": np.bincount(labels).min(),
        "FitSeconds": round(fit_seconds, 2)
    })

    # Choose the highest silhouette score; higher means clearer cluster separation.
    if silhouette > best_silhouette:

        best_silhouette = silhouette
        best_k = k
        best_labels = labels
        best_model = model

    print(
        f"K={k}: Silhouette={silhouette:.4f}, "
        f"DB={davies_bouldin:.4f}",
        flush=True
    )


# Save tuning results
comparison = pd.DataFrame(results)

comparison["BestSilhouette"] = comparison["K"] == best_k

comparison.to_csv(
    TUNED_DIR / "kmeans_tuning_results.csv",
    index=False
)

comparison.to_excel(
    TUNED_DIR / "kmeans_tuning_results.xlsx",
    index=False
)


# Keep original RowId values so profiles can match labels to source bookings.
# Save cluster assignments
pd.DataFrame({
    "RowId": X.index,
    "Cluster": best_labels
}).to_csv(
    TUNED_DIR / "kmeans_tuned_assignments.csv",
    index=False
)


# Save selected features
pd.DataFrame({
    "Feature": X.columns
}).to_csv(
    TUNED_DIR / "selected_features.csv",
    index=False
)


# PCA projects processed features to two dimensions for a readable plot.
# PCA visualization
pca = PCA(n_components=2, random_state=RANDOM_STATE)

X_pca = pca.fit_transform(X_dense)

# Inspect the booking with the largest first PCA coordinate to understand that extreme.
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

plt.savefig(
    TUNED_DIR / "kmeans_tuned_pca_plot.png",
    dpi=150
)

plt.close()


# Save PCA points
pd.DataFrame({
    "RowId": X.index,
    "Cluster": best_labels,
    "PC1": X_pca[:, 0],
    "PC2": X_pca[:, 1]
}).to_csv(
    TUNED_DIR / "kmeans_tuned_pca_points.csv",
    index=False
)


# Save the fitted model, preprocessing, and PCA for later reuse.
# Save final clustering artifacts
joblib.dump(
    best_model,
    ARTIFACTS_DIR / "kmeans_model.joblib"
)

joblib.dump(
    preprocessor,
    ARTIFACTS_DIR / "clustering_preprocessor.joblib"
)

joblib.dump(
    pca,
    ARTIFACTS_DIR / "clustering_pca.joblib"
)


# Display best configuration
print("\nBest K:", best_k)
print("Best Silhouette:", best_silhouette)
print("Cluster sizes:", np.bincount(best_labels))

print("PC1 variance:", pca.explained_variance_ratio_[0])
print("PC2 variance:", pca.explained_variance_ratio_[1])
print("Total explained variance:", pca.explained_variance_ratio_.sum())

print("\nResults saved in:", TUNED_DIR)
print("Clustering artifacts saved in:", ARTIFACTS_DIR)
