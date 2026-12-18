# E05 clustering: 11 features without ADR

Run from the project root with the Python environment in `requirements.txt`.
`src/clustering/config.py` sets `EXPERIMENT_NAME = "E05_reduced_11_features"` and removes
`StaysInWeekendNights`, `StaysInWeekNights`, `PreviousCancellations`,
`BookingChanges`, `DistributionChannel`, and `ADR`. The default loader already excludes ADR. The scripts drop the five remaining fields.
Both studies exclude `RowId 8455` because of its unusual rate, so cohort selection retains this historical price-based decision. The remaining inputs are `LeadTime`, `Adults`, `Children`,
`TotalOfSpecialRequests`, `ArrivalDateMonth`, `Meal`, `Country`, `MarketSegment`,
`ReservedRoomType`, `DepositType`, and `CustomerType`. Numerical inputs are standardized;
categorical inputs receive the existing replacements and one-hot encoding.

## Reproduce

```powershell
python -m src.clustering.kmeans_baseline
python -m src.clustering.kmeans_tuning
python -m src.clustering.cluster_profile
python -m src.clustering.agglomerative_baseline
python -m src.clustering.agglomerative_tuning
python -m src.clustering.agglomerative_profile
python -m src.clustering.dbscan_baseline
python -m src.clustering.dbscan_tuning
python -m src.clustering.dbscan_profile
python -m src.clustering.clustering_comparison
python -m src.clustering.experiment_summary
python -m src.clustering.verify_artifacts
python -m unittest discover -s tests -p 'test_*.py' -q
```

K-Means baseline uses `K=2`; tuning tries `K=2..14`, `random_state=42`,
`n_init=10`, and selects the highest silhouette on the fixed 5,000 booking sample.
Both fits use all 78,894 eligible bookings. K-Means Davies-Bouldin uses all fitted
bookings. Agglomerative baseline uses `K=2`, Ward, Euclidean. Its tuning tries
`K=2..7`, Ward/single/complete/average linkage, and Euclidean/Manhattan distances
(skipping Ward/Manhattan). It selects the highest silhouette with every cluster
at least 1% of the 5,000 booking sample. DBSCAN baseline uses `eps=0.5`,
`min_samples=5`, Euclidean. Its tuning tries `eps=1.0..3.25` in steps of `0.25`
and `min_samples=5,10,15,20`, selecting highest silhouette (Davies-Bouldin
breaks ties) among configurations with 2–7 clusters, minimum cluster size 1%,
and at most 20% noise. Both sampled algorithms use the same seed 42 sample.
DBSCAN silhouette and Davies-Bouldin omit noise.

Tuned profiles describe the selected clusters using original numerical and
categorical values. ADR is joined from source rows only after assignments are
saved, and appears as a descriptive mean. It does not enter preprocessing,
PCA, distances, evaluation, or selection.

Results live in `outputs/clustering/E05_reduced_11_features/`, with each
algorithm's `baseline/`, `tuned/`, and `analysis/` folders, `comparison/`, and
`experiment_summary.xlsx`. Fitted models, each fitted preprocessor, and PCA
objects are built locally in `artifacts/clustering/E05_reduced_11_features/`. The summary
shows E04 and E05 tuned results side by side. Their feature spaces differ, so
score differences are descriptive and are not a controlled quality comparison.

The final comparison scores and ARI use the matched sample after excluding
DBSCAN noise; contingency tables and cluster sizes include all 5,000 matched
bookings. Excluding DBSCAN noise from the common score subset may favor DBSCAN.
Every score table states its evaluation population.
