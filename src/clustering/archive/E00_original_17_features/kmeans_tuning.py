"""Compare K-Means cluster counts using the selected booking features."""

from pathlib import Path
import sys
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import davies_bouldin_score, silhouette_score

# Running this file directly requires the project root on Python's import path.
if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.preprocessing.datasets import load_clustering_data


# Check output files before the long search; Excel can lock an open CSV or workbook.
output_dir = Path(__file__).resolve().parents[2] / "outputs" / "clustering"
output_dir.mkdir(parents=True, exist_ok=True)
for name in (
    "kmeans_tuning_results.csv",
    "kmeans_tuning_results.xlsx",
    "kmeans_tuned_assignments.csv",
    "kmeans_tuned_pca_plot.png",
    "kmeans_tuned_pca_points.csv",
):
    path = output_dir / name
    if path.exists():
        try:
            with path.open("ab"):
                pass
        except PermissionError:
            raise SystemExit(f"Close {name} in Excel before running tuning.")

# Prepare the data once so every K is compared on the same booking representation.
data = load_clustering_data()
X = data["X"]
processed = data["preprocessor"].fit_transform(X)

# Use the same fixed silhouette sample as the current K=2 baseline.
sample_ids = np.random.default_rng(42).choice(len(X), size=5000, replace=False)
if hasattr(processed, "toarray"):
    dense_processed = processed.toarray()
else:
    dense_processed = processed

results = []
best_silhouette = -1

# Fit every K on the same data; 2 through 14 are the candidate cluster counts.
for k in range(2, 15):
    model = KMeans(n_clusters=k, random_state=42, n_init=10)
    start = perf_counter()
    labels = model.fit_predict(processed)
    fit_seconds = perf_counter() - start

    # Score a fixed sample because silhouette compares many booking pairs; higher is better.
    silhouette = silhouette_score(processed[sample_ids], labels[sample_ids])
    # Score all bookings for compactness and separation; lower is better.
    davies_bouldin = davies_bouldin_score(dense_processed, labels)
    smallest_cluster = np.bincount(labels).min()

    results.append({
        "K": k,
        "Inertia": model.inertia_,
        "Silhouette": silhouette,
        "Davies_Bouldin": davies_bouldin,
        "SmallestCluster": smallest_cluster,
        "FitSeconds": round(fit_seconds, 2),
        "SilhouetteSampleSize": len(sample_ids),
        "DaviesBouldinBookings": len(X),
    })

    # Keep the K with the highest sampled silhouette score.
    if silhouette > best_silhouette:
        best_silhouette = silhouette
        best_k = k
        best_labels = labels

    print(f"K={k}: silhouette={silhouette:.4f}, Davies-Bouldin={davies_bouldin:.4f}",
          flush=True)

comparison = pd.DataFrame(results)
comparison["BestSilhouette"] = comparison["K"].eq(best_k)
comparison.to_csv(output_dir / "kmeans_tuning_results.csv", index=False)
with pd.ExcelWriter(output_dir / "kmeans_tuning_results.xlsx") as writer:
    comparison.to_excel(writer, sheet_name="All metrics", index=False)
    comparison[["K", "Inertia"]].to_excel(writer, sheet_name="Inertia", index=False)
    comparison[["K", "Silhouette"]].to_excel(writer, sheet_name="Silhouette", index=False)
    comparison[["K", "Davies_Bouldin"]].to_excel(
        writer, sheet_name="Davies-Bouldin", index=False
    )
    # Widen the columns so Excel shows the headings and values.
    for sheet in writer.sheets.values():
        for column in sheet.columns:
            sheet.column_dimensions[column[0].column_letter].width = 24
# Save original booking IDs so profiles can match labels back to source rows.
pd.DataFrame({"RowId": X.index, "Cluster": best_labels}).to_csv(
    output_dir / "kmeans_tuned_assignments.csv", index=False
)

# Show the winning clusters in two dimensions. PCA is only for this picture.
pca = PCA(n_components=2, random_state=42)
X_pca = pca.fit_transform(dense_processed)

for cluster in range(best_k):
    plt.scatter(
        X_pca[best_labels == cluster, 0],
        X_pca[best_labels == cluster, 1],
        label=f"Cluster {cluster}",
        s=5,
        alpha=0.4,
    )

plt.xlabel("PC1")
plt.ylabel("PC2")
plt.title(f"K-Means Clustering (K={best_k})")
plt.legend()
plt.savefig(output_dir / "kmeans_tuned_pca_plot.png", dpi=150)
plt.close()

pd.DataFrame({
    "RowId": X.index,
    "Cluster": best_labels,
    "PC1": X_pca[:, 0],
    "PC2": X_pca[:, 1],
}).to_csv(output_dir / "kmeans_tuned_pca_points.csv", index=False)

print(f"\nBest K by silhouette: {best_k}")
print("PC1 variance:", pca.explained_variance_ratio_[0])
print("PC2 variance:", pca.explained_variance_ratio_[1])
print("Total explained variance:", pca.explained_variance_ratio_.sum())
print(f"Results saved in: {output_dir}")
