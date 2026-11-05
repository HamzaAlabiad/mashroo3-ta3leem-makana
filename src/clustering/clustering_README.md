# Clustering — K-Means Baseline (Milestone 1)

## Objective
Discover groups of City Hotel bookings based on **guest composition**, with room choice and length of stay as supporting characteristics. This is an **unsupervised** task; no cancellation or price target is used.

## Data and preprocessing
- Dataset: `data/H2.csv` (79,330 bookings).
- Eligible for clustering: **78,895 bookings** after the shared data-quality checks.
- Six selected features:
  - Numerical: `Adults`, `Children`, `Babies`, `StaysInWeekNights`, `StaysInWeekendNights`
  - Categorical: `ReservedRoomType`
- Shared preprocessing: numerical imputation/scaling and categorical encoding, using `load_clustering_data()` from `src/preprocessing/datasets.py`. The six source features become **12 processed columns** in this run.
- The fitted model uses all eligible bookings. Silhouette evaluation uses a reproducible sample of 1,500 bookings.

## Baseline model
- Algorithm: `KMeans(n_clusters=3, random_state=42, n_init=10)`
- **K = 3 is an initial baseline, not an optimized choice.**

### Results

| Metric | Value |
|---|---:|
| Inertia | 293,505.98 |
| Silhouette Score (1,500-booking sample) | 0.2933 |
| Davies–Bouldin Index (all eligible bookings) | 1.1494 |

| Cluster | Bookings | Preliminary interpretation |
|---|---:|---|
| 0 | 5,093 | Family-like bookings (average 1.88 adults, 1.42 children) |
| 1 | 15,364 | Mostly single-adult bookings (average 1.00 adult) |
| 2 | 58,438 | Mostly multiple-adult bookings (average 2.08 adults) |

Room A is the most common reservation type in every cluster. Room F is comparatively common in cluster 0 (29.73%), versus 0.21% in cluster 1 and 0.40% in cluster 2. Cluster names describe observed booking attributes, **not confirmed personal relationships**.

The Silhouette Score suggests some grouping structure but limited separation. A comparison of several K values is needed before selecting an optimized model.

## Run
From the **project root** on Windows, after installing dependencies:

```powershell
.\.venv\Scripts\python.exe -m src.clustering.kmeans_baseline
```

The script generates these files under `outputs/clustering/`:
- `kmeans_baseline_metrics.csv`
- `kmeans_cluster_profiles.csv`
- `kmeans_room_distribution.csv`

## Leakage considerations
The clustering input uses booking characteristics rather than outcome fields such as `IsCanceled`, `ReservationStatus`, or `ReservationStatusDate`. The analysis assumes the selected guest counts, stay lengths, and reserved room type reflect information known at booking creation; changes later in the booking lifecycle remain a limitation to document.

## Next steps (Milestone 2)
Compare multiple K values and tuned configurations, assess cluster stability and interpretation, and compare K-Means against other required clustering algorithms. Add PCA visualizations and final report/application integration.
