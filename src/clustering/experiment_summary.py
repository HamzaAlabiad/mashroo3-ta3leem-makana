"""Collect E05 results and descriptive E04 counterparts in one workbook."""

import pandas as pd

from src.clustering.config import OUTPUT_DIR, PROJECT_ROOT


old_dir = PROJECT_ROOT / "outputs" / "clustering"
specs = {
    "KMeans": ("E04_reduced_12_features", "kmeans", "BestSilhouette"),
    "Agglomerative": ("Agglomerative_12_features", "agglomerative", "SelectedConfiguration"),
    "DBSCAN": ("DBSCAN_12_features", "dbscan", "SelectedConfiguration"),
}
baseline_rows = []
parameter_rows = []
era_rows = []

for algorithm, (old_name, stem, selected_column) in specs.items():
    base = OUTPUT_DIR / algorithm
    baseline_file = "kmeans_baseline_metrics.csv" if algorithm == "KMeans" else "baseline_metrics.csv"
    baseline = pd.read_csv(base / "baseline" / baseline_file).iloc[0]
    fitted_bookings = int(baseline["Bookings"])
    current = pd.read_csv(base / "tuned" / f"{stem}_tuning_results.csv")
    previous = pd.read_csv(old_dir / old_name / "tuned" / f"{stem}_tuning_results.csv")
    chosen = current.loc[current[selected_column]].iloc[0]
    old_chosen = previous.loc[previous[selected_column]].iloc[0]

    for stage, row in (("Baseline", baseline), ("Tuned", chosen)):
        if algorithm == "KMeans":
            fit_population = f"All {fitted_bookings} eligible bookings"
            score_population = "Fixed 5000 booking sample"
            db_population = f"All {fitted_bookings} eligible bookings"
        elif algorithm == "Agglomerative":
            fit_population = score_population = db_population = "Fixed 5000 booking sample"
        else:
            fit_population = "Fixed 5000 booking sample"
            n = int(row["EvaluationBookings"])
            score_population = db_population = f"{n} nonnoise bookings from fixed 5000 sample"
        baseline_rows.append({
            "Algorithm": algorithm, "Stage": stage, "FitPopulation": fit_population,
            "SilhouettePopulation": score_population, "DaviesBouldinPopulation": db_population,
            "Silhouette": row["Silhouette"], "Davies_Bouldin": row["Davies_Bouldin"],
            "NoisePercentage": row.get("NoisePercentage", 0), "FeatureSpace": "E05 11 features",
        })

    parameters = {"Algorithm": algorithm, "FeatureSpace": "E05 11 features"}
    for column in ("K", "Linkage", "Metric", "Epsilon", "MinSamples"):
        if column in chosen.index:
            parameters[column] = chosen[column]
    parameter_rows.append(parameters)

    for experiment, row in (("E04 counterpart", old_chosen), ("E05", chosen)):
        if algorithm == "KMeans":
            population = f"Fixed 5000 sample for silhouette; all {fitted_bookings} for Davies-Bouldin"
        elif algorithm == "Agglomerative":
            population = "Fixed 5000 booking sample"
        else:
            population = f"{int(row['EvaluationBookings'])} nonnoise bookings from fixed 5000 sample"
        era_rows.append({
            "Algorithm": algorithm, "Experiment": experiment,
            "FeatureSpace": "12 features including ADR" if experiment == "E04 counterpart" else "11 features excluding ADR",
            "EvaluationPopulation": population, "Silhouette": row["Silhouette"],
            "Davies_Bouldin": row["Davies_Bouldin"],
            "NoisePercentage": row.get("NoisePercentage", 0),
            "Interpretation": "Descriptive only: feature spaces differ",
        })

final = pd.read_csv(OUTPUT_DIR / "comparison" / "performance_comparison.csv")
notes = pd.DataFrame({"Note": [
    "E04 and E05 use different feature spaces; score differences are not a controlled comparison of clustering quality.",
    "The final common sample excludes DBSCAN noise for all algorithms; this may favor DBSCAN.",
    "Contingency tables and cluster sizes use all matched 5000 bookings, including DBSCAN noise.",
]})
with pd.ExcelWriter(OUTPUT_DIR / "experiment_summary.xlsx", engine="openpyxl") as writer:
    pd.DataFrame(baseline_rows).to_excel(writer, sheet_name="Baseline vs Tuned", index=False)
    pd.DataFrame(parameter_rows).to_excel(writer, sheet_name="Best Parameters", index=False)
    pd.DataFrame(era_rows).to_excel(writer, sheet_name="E04 vs E05", index=False)
    final.to_excel(writer, sheet_name="Final Algorithms", index=False)
    notes.to_excel(writer, sheet_name="Interpretation", index=False)

print(f"Summary saved in: {OUTPUT_DIR / 'experiment_summary.xlsx'}")
