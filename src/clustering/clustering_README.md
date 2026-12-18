# K-Means baseline: selected full-booking features

## Run

From the project root:

```powershell
python -m src.clustering.kmeans_baseline
```

The script uses the 17 selected features documented in `docs/clustering-feature-investigation.md`. The shared loader admits 78,895 of the 79,330 City Hotel bookings using the team's existing row rules. `IsCanceled`, `ReservationStatus`, and `ReservationStatusDate` are not inputs. The shared preprocessor standardizes the 9 numerical features and one-hot encodes the 8 categorical features, producing 217 columns for K-Means. The min-max scaling in the feature investigation is only a diagnostic; it is not the model's preprocessing.

## One baseline model

`KMeans(n_clusters=2, random_state=42, n_init=10)` fits all eligible bookings. Two clusters are the simplest nontrivial baseline; this is not the chosen number of clusters. `random_state=42` makes its random starts reproducible; `n_init=10` tries ten starts and keeps the best fit.

Silhouette evaluates a **random sample of 5,000 bookings**, drawn without replacement with seed 42. Comparing all 78,895 bookings to one another would require about 6.2 billion pairs; a full float64 pairwise-distance matrix would occupy about 46 GiB if materialized. The 5,000-booking sample is a practical baseline estimate, not a guarantee of precision. Davies-Bouldin and inertia use **all 78,895 bookings**. No final outcome field is used for fitting, evaluation, or parameter selection.

`FitSeconds` times only the K-Means fit, excluding data loading, preprocessing, and metric calculations.

| Metric | Baseline result |
|---|---:|
| Inertia, all 78,895 bookings | 925,631.29 |
| Silhouette, 5,000-booking sample | 0.1034 |
| Davies-Bouldin, all 78,895 bookings | 2.7971 |

Higher silhouette and lower Davies-Bouldin generally indicate better separated clusters. The low silhouette suggests weak separation in this baseline. Inertia by itself cannot choose K because it generally falls as K increases.

## Preliminary cluster profiles

The means below use the original booking values, not standardized or one-hot values. The saved `kmeans_cluster_profiles.csv` includes **all 17 selected features**: the mean of each numerical feature and the most common value of each categorical feature, plus the booking count. A most common category can hide other categories, which is why the separate room-percentage file is also saved. Cluster numbers are arbitrary labels.

| Cluster | Bookings | Avg. adults | Avg. children | Avg. lead time | Avg. ADR | Avg. special requests | Room A | Room D | Room F |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 40,659 | 1.67 | 0.01 | 139.04 | 87.99 | 0.13 | 94.91% | 3.23% | 0.10% |
| 1 | 38,236 | 2.05 | 0.18 | 79.53 | 124.86 | 0.99 | 61.93% | 27.21% | 4.55% |

Cluster 0 has longer lead times, lower ADR and fewer special requests; most booked Room A. Cluster 1 has more adults, children, special requests, and Room D/F bookings. These are booking descriptions, not claims about the guests' personal relationships. The clusters need comparison with other K values before any stronger interpretation.

## Code in order

1. `load_clustering_data()` returns eligible rows, the selected columns, and a fresh shared preprocessor. `fit_transform(X)` learns numerical scaling and categorical encoding from those rows and converts them to model inputs.
2. `fit_predict(processed)` fits K-Means and returns one cluster number per booking.
3. `default_rng(42).choice(..., size=5000, replace=False)` picks a repeatable silhouette sample with no repeated bookings. Davies-Bouldin uses the full processed data, converted to a dense array because that metric needs it here.
4. `groupby("Cluster")` counts bookings and averages numerical characteristics. For each categorical field, `value_counts().idxmax()` finds the most common value in that cluster. `crosstab(..., normalize="index")` calculates room-type proportions within each cluster.
5. `to_csv(...)` saves `kmeans_baseline_metrics.csv`, `kmeans_cluster_profiles.csv`, `kmeans_room_distribution.csv`, and `kmeans_baseline_assignments.csv` under `outputs/clustering/`. The assignments file has each original `RowId` and its baseline cluster so the baseline membership is preserved.

## K-Means parameter search

Run from the project root:

```powershell
python -m src.clustering.kmeans_tuning
```

The tuning script uses the same 17 features, shared preprocessing, full eligible population, random seed 42, ten K-Means starts, and fixed 5,000-booking silhouette sample as the baseline. It fits K=2 through K=14 on all 78,895 bookings. **The highest silhouette score is the selection rule**; Davies-Bouldin, inertia, smallest-cluster size, and fit time are recorded for context. No final booking outcome is used.

Close the tuning CSV and Excel workbook before rerunning. Excel may lock open files. The script checks its output files at the start and stops with the locked filename before spending time fitting K-Means.

| K | Silhouette, 5,000 sample | Davies-Bouldin, all bookings | Smallest cluster |
|---:|---:|---:|---:|
| 2 | 0.1034 | 2.7971 | 38,236 |
| 3 | 0.1076 | 2.3885 | 5,077 |
| 4 | 0.1031 | 2.3198 | 5,050 |
| 5 | **0.1078** | 2.1163 | 2,847 |
| 6 | 0.0973 | 2.2230 | 2,846 |
| 7 | 0.1022 | 2.0933 | 2,800 |
| 8 | 0.1033 | 2.0354 | 2,790 |
| 9 | 0.1038 | 1.8877 | 70 |
| 10 | 0.1072 | 1.8576 | 70 |
| 11 | 0.1020 | 1.9717 | 86 |
| 12 | 0.0944 | 1.9517 | 86 |
| 13 | 0.0956 | 1.9657 | 86 |
| 14 | 0.0932 | 2.0181 | 48 |

K=5 is the best configuration **under the stated silhouette rule**. Its score is only about 0.0003 above K=3, so this result is not strong evidence that five clusters are intrinsically better. Davies-Bouldin is lowest at K=10, but K=9 through K=14 each create a cluster of at most 86 bookings. We will interpret and visualize the K=5 clusters before treating them as the final segmentation.

The script saves every comparison row in `kmeans_tuning_results.csv` and `kmeans_tuning_results.xlsx`, including fit time and a `BestSilhouette` flag. The Excel workbook has an `All metrics` sheet and three two-column sheets named `Inertia`, `Silhouette`, and `Davies-Bouldin`. It saves each booking's source `RowId` and K=5 cluster in `kmeans_tuned_assignments.csv`. These files are separate from all baseline outputs.

### Plot the results in Excel

1. Open `outputs/clustering/kmeans_tuning_results.xlsx`.
2. On the **Inertia** sheet, select `A1:B14`. Choose **Insert > Scatter (X, Y) > Scatter with Straight Lines and Markers**. Title the chart **Inertia vs K**. The curve's bend is the elbow; a lower inertia always follows from adding more clusters, so do not select K from the lowest point alone.
3. Repeat with `A1:B14` on **Silhouette**. Title it **Silhouette vs K**. Higher is better under our selection rule; K=5 is the highest of the tested values.
4. Repeat with `A1:B14` on **Davies-Bouldin**. Title it **Davies-Bouldin vs K**. Lower is better; K=10 is lowest in this search.

Set the horizontal axis title to **K (number of clusters)** and the vertical axis title to the metric name. Use separate charts because inertia, silhouette, and Davies-Bouldin have very different numerical scales. `SmallestCluster` and `FitSeconds` are also available on `All metrics` if you want to inspect cluster balance and runtime.

The tuning code prepares data once, then `range(2, 15)` tries K=2 through K=14. `perf_counter()` times each fit. `silhouette_score()` evaluates the same fixed sample for every K, while `davies_bouldin_score()` evaluates all bookings. `np.bincount(labels).min()` reports the smallest cluster; the `if silhouette > best_silhouette` block remembers the best result. `to_csv()` saves the comparison and winning assignments.

## Investigate the K=5 clusters

Run from the project root:

```powershell
python -m src.clustering.kmeans_k5_profile
```

The script reads the saved K=5 assignments and the original selected booking values. It checks that source `RowId` values align before attaching cluster labels. It does not fit K-Means again. It saves a five-row `kmeans_k5_cluster_profile.csv`, a complete `kmeans_k5_category_percentages.csv`, and `kmeans_k5_profile.xlsx` with `Cluster summary`, `Category percentages`, and `Numeric separation` sheets.

It also saves `kmeans_feature_separation.csv` and a `Numeric separation` workbook sheet. For each numerical feature, `SeparationRatio` is the variation between cluster means divided by the total variation across all bookings. A value near 1 means the five cluster means account for much of that feature's variation; a value near 0 means little. The current ranking starts with `Children` (0.853), `BookingChanges` (0.581), and `LeadTime` (0.538). In Excel, select `A1:B10` on `Numeric separation` and insert a bar chart. This describes the existing K=5 result using original numerical values. It does not cover categorical features or establish how the clustering would change if a feature were removed and K-Means refitted.

The summary shows booking count, share of eligible bookings, the average of each of the 9 numerical features, and the most common value of each of the 8 categorical features. In the category-percentage sheet, filter `Feature` and `Cluster` to see how common every category is within a cluster. A common category alone can hide these differences.

| Cluster | Bookings | Share | Main observed pattern |
|---:|---:|---:|---|
| 0 | 4,845 | 6.14% | Average 1.44 children and ADR 155.35; Room F makes up 30.82% of reservations. |
| 1 | 29,715 | 37.66% | Average 2.11 adults and 1.00 special request; 86.27% are in `Online TA` market segment. |
| 2 | 28,640 | 36.30% | Shorter stays and ADR 91.77 on average; 92.04% reserved Room A. |
| 3 | 2,847 | 3.61% | Average 2.49 booking changes, far above the other clusters. |
| 4 | 12,848 | 16.28% | Average lead time 292.24 days; 56.25% are `Groups` and 63.16% have `Non Refund` deposits. |

These are preliminary booking descriptions. Cluster numbers are arbitrary, and the K=5 silhouette score is low (0.1078). The profile helps explain what K-Means grouped; it does not establish real customer types or prove that K=5 is the final choice.

In the profile code, `groupby("Cluster")` counts bookings and averages numerical fields. `value_counts().idxmax()` finds each cluster's most common category. The category table counts every label and divides by its cluster size to get `PercentInCluster`. `to_csv()` and `ExcelWriter` save the same results for inspection.

## PCA picture of the tuned K-Means clusters

The same `python -m src.clustering.kmeans_tuning` command also creates `kmeans_tuned_pca_plot.png` and `kmeans_tuned_pca_points.csv` in `outputs/clustering/`. The CSV has each booking's `RowId`, winning `Cluster`, `PC1`, and `PC2` for an Excel XY scatter chart.

At the end of the tuning script, `PCA(n_components=2, random_state=42)` creates two repeatable axes from the same processed features used by K-Means. `fit_transform(dense_processed)` gives each eligible booking two plot coordinates. The loop draws the points for each cluster using `best_labels`, with `s=5` for small dots and `alpha=0.4` so overlapping dots remain visible. `savefig(..., dpi=150)` saves the chart. The three printed values show the variance explained by PC1, PC2, and both together. On the current data they are 15.3%, 9.9%, and 25.2%. This is a partial two-dimensional view; the K-Means model and selection metrics use the full processed feature space.

## Requirements checklist

- [x] Use H2, selected source features, shared encoding and scaling, and full eligible data for K-Means.
- [x] Run and document one untuned baseline with internal metrics and preliminary interpretation.
- [x] Compare K=2 through K=14, record the search space and metrics, and select the highest-silhouette configuration.
- [x] Export the tuning metrics to Excel with separate sheets for the three clustering measures.
- [x] Profile all five K=5 clusters using original features and category percentages.
- [ ] Compare at least two other clustering algorithms, each baseline and optimized.
- [x] Add a PCA-based two-dimensional visualization for the tuned K-Means result.
- [ ] Add a hierarchical dendrogram where practical and complete the final leakage audit.
