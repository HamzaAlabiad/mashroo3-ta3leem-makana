import joblib

from src.preprocessing.datasets import load_clustering_data
from src.preprocessing.policies import apply_category_replacements
from src.clustering.config import (
    ARTIFACTS_DIR, REMOVED_FEATURES, EXCLUDED_BOOKINGS
)

# Loading each saved model checks that its artifact exists and can be deserialized.
# Load all models
kmeans = joblib.load(ARTIFACTS_DIR / "kmeans_model.joblib")
agglomerative = joblib.load(ARTIFACTS_DIR / "agglomerative_model.joblib")
dbscan = joblib.load(ARTIFACTS_DIR / "dbscan_model.joblib")

# Load preprocessing and PCA
preprocessor = joblib.load(ARTIFACTS_DIR / "clustering_preprocessor.joblib")
agglomerative_preprocessor = joblib.load(ARTIFACTS_DIR / "agglomerative_preprocessor.joblib")
dbscan_preprocessor = joblib.load(ARTIFACTS_DIR / "dbscan_preprocessor.joblib")
pca = joblib.load(ARTIFACTS_DIR / "clustering_pca.joblib")
agglomerative_pca = joblib.load(ARTIFACTS_DIR / "agglomerative_pca.joblib")
dbscan_pca = joblib.load(ARTIFACTS_DIR / "dbscan_pca.joblib")

# Reuse the experiment's feature and row rules for a small artifact check.
# Select five existing bookings
X = load_clustering_data()["X"]
X = X.drop(columns=REMOVED_FEATURES)
X = X.drop(index=EXCLUDED_BOOKINGS)
X = apply_category_replacements(X)

bookings = X.head(5)

# Apply saved preprocessing
X_processed = preprocessor.transform(bookings)

# K-Means can assign new bookings after the saved preprocessing step.
# Predict using the saved K-Means model
labels = kmeans.predict(X_processed)

print("Predicted clusters:", labels)

# Apply saved PCA objects
if hasattr(X_processed, "toarray"):
    X_processed = X_processed.toarray()

print("K-Means PCA:", pca.transform(X_processed))
print("Agglomerative PCA:", agglomerative_pca.transform(X_processed))
print("DBSCAN PCA:", dbscan_pca.transform(X_processed))
for name, fitted in (("Agglomerative", agglomerative_preprocessor), ("DBSCAN", dbscan_preprocessor)):
    transformed = fitted.transform(bookings)
    if hasattr(transformed, "toarray"):
        transformed = transformed.toarray()
    if transformed.shape != X_processed.shape:
        raise ValueError(f"{name} preprocessor shape does not match saved PCA inputs")

# These models store labels for fitted bookings rather than predicting new ones here.
print("Agglomerative bookings:", len(agglomerative.labels_))
print("DBSCAN bookings:", len(dbscan.labels_))

print("All artifacts loaded successfully")
