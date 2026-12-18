"""Build a read-only report package from saved clustering results."""

from pathlib import Path
import shutil
import subprocess
import sys
import zipfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.preprocessing.policies import apply_category_replacements


ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "outputs" / "clustering"
E05 = RESULTS / "E05_reduced_11_features"
PACKAGE = ROOT / "clustering_report_package"
ZIP = ROOT / "clustering_report_package.zip"
if PACKAGE.exists() or ZIP.exists():
    raise FileExistsError("Report package already exists; keep the previous copy intact")

plt.rcParams.update({"figure.figsize": (9, 5.5), "font.size": 10,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.2, "savefig.dpi": 300})
PALETTE = {"KMeans": plt.get_cmap("tab10"), "Agglomerative": plt.get_cmap("Set2"),
           "DBSCAN": plt.get_cmap("Dark2")}


def save(path, title, xlabel, ylabel, legend=False):
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    if legend:
        plt.legend(loc="best", fontsize=8)
    plt.tight_layout()
    plt.savefig(path, dpi=300)
    plt.close()


def bars(path, labels, values, title, ylabel, colors=None, rotation=0):
    plt.figure()
    plt.bar([str(x) for x in labels], values, color=colors or "#286090")
    plt.xticks(rotation=rotation, ha="right" if rotation else "center")
    save(path, title, "", ylabel)


def line_chart(path, table, x, y, group, title, xlabel, ylabel):
    plt.figure()
    if group:
        for name, part in table.groupby(group, sort=False):
            part = part.sort_values(x)
            plt.plot(part[x], part[y], marker="o", markersize=3, label=str(name))
    else:
        table = table.sort_values(x)
        plt.plot(table[x], table[y], marker="o", markersize=4, color="#286090")
    save(path, title, xlabel, ylabel, bool(group))


def grouped_bars(path, labels, series, title, ylabel, colors):
    plt.figure(figsize=(max(9, len(labels) * 0.8), 5.5))
    x = np.arange(len(labels))
    width = 0.82 / len(series)
    for i, (name, values) in enumerate(series.items()):
        plt.bar(x - 0.41 + width * (i + 0.5), values, width,
                label=str(name), color=colors(i))
    plt.xticks(x, labels, rotation=35, ha="right")
    save(path, title, "", ylabel, True)


# Copy original results. Historical E04 includes its separate 12-feature algorithm runs.
(PACKAGE / "01_feature_investigation").mkdir(parents=True)
shutil.copytree(RESULTS / "E00_original_17_features" / "feature_selection",
                PACKAGE / "01_feature_investigation" / "feature_selection")
for name in ("clustering-feature-investigation.md", "feature-decisions.md"):
    src = ROOT / "docs" / name
    if src.exists():
        shutil.copy2(src, PACKAGE / "01_feature_investigation" / name)

history = PACKAGE / "02_historical_experiments"
for n, name in enumerate(("E00_original_17_features", "E01_reduced_14_features",
                          "E02_14_features_without_outlier", "E03_17_features_without_outlier",
                          "E04_reduced_12_features")):
    target = history / f"E{n:02d}"
    shutil.copytree(RESULTS / name, target / name)
for name in ("Agglomerative_12_features", "DBSCAN_12_features",
             "Agglomerative_12_features_10000", "DBSCAN_12_features_full"):
    shutil.copytree(RESULTS / name, history / "E04" / name)
shutil.copytree(RESULTS / "comparison", history / "E04" / "comparison")

final_dir = PACKAGE / "04_E05_final_experiment"
for algorithm in ("KMeans", "Agglomerative", "DBSCAN"):
    shutil.copytree(E05 / algorithm, final_dir / algorithm)
    (final_dir / algorithm / "visuals").mkdir()
shutil.copytree(E05 / "comparison", PACKAGE / "05_final_comparison")
shutil.copy2(E05 / "experiment_summary.xlsx", PACKAGE / "experiment_summary.xlsx")

sampling = PACKAGE / "03_sampling_analysis"
sampling.mkdir()
shutil.copy2(RESULTS / "Agglomerative_12_features" / "analysis" / "sampling_analysis.xlsx",
             sampling / "E04_sampling_analysis.xlsx")

# E05 sampling diagnostics use saved assignments and original source rows only.
source = apply_category_replacements(pd.read_csv(ROOT / "data" / "H2.csv"))
full_ids = pd.read_csv(E05 / "KMeans" / "tuned" / "kmeans_tuned_assignments.csv")["RowId"]
sample_ids = pd.read_csv(E05 / "Agglomerative" / "tuned" / "agglomerative_tuned_assignments.csv")["RowId"]
selected = pd.read_csv(E05 / "KMeans" / "tuned" / "selected_features.csv")["Feature"].tolist()
numeric = [f for f in selected if pd.api.types.is_numeric_dtype(source[f])]
categorical = [f for f in selected if f not in numeric]
full = source.loc[full_ids]
sample = source.loc[sample_ids]
sample_numeric = pd.DataFrame({"Feature": numeric, "FullMean": full[numeric].mean().values,
                               "SampleMean": sample[numeric].mean().values,
                               "FullSTD": full[numeric].std().values,
                               "SampleSTD": sample[numeric].std().values})
sample_categorical = []
for feature in categorical:
    a = full[feature].value_counts(normalize=True).mul(100)
    b = sample[feature].value_counts(normalize=True).mul(100)
    sample_categorical.append({"Feature": feature,
                               "MaxDifferencePercentagePoints": a.subtract(b, fill_value=0).abs().max()})
sample_numeric.to_csv(sampling / "E05_numerical_representativeness.csv", index=False)
pd.DataFrame(sample_categorical).to_csv(sampling / "E05_categorical_representativeness.csv", index=False)
grouped_bars(sampling / "E05_numerical_means.png", numeric,
             {"Full (78,894)": sample_numeric.FullMean, "Sample (5,000)": sample_numeric.SampleMean},
             "E05 sampling: numerical means", "Original units", plt.get_cmap("Set2"))
bars(sampling / "E05_categorical_max_difference.png", categorical,
     [x["MaxDifferencePercentagePoints"] for x in sample_categorical],
     "E05 sampling: largest category share difference", "Percentage points", rotation=35)
old_num = pd.read_excel(sampling / "E04_sampling_analysis.xlsx", sheet_name="Numerical")
old_cat = pd.read_excel(sampling / "E04_sampling_analysis.xlsx", sheet_name="Categorical")
grouped_bars(sampling / "E04_numerical_means.png", old_num.iloc[:, 0].tolist(),
             {"Full": old_num.FullMean, "Sample": old_num.SampleMean},
             "E04 sampling: numerical means", "Original units", plt.get_cmap("Set2"))
bars(sampling / "E04_categorical_max_difference.png", old_cat.Feature,
     old_cat.MaxDifference, "E04 sampling: largest category share difference",
     "Percentage points", rotation=35)

# Feature investigation charts use historical tuning tables and saved feature lists.
hist_names = ["E00_original_17_features", "E01_reduced_14_features",
              "E02_14_features_without_outlier", "E03_17_features_without_outlier",
              "E04_reduced_12_features"]
best = []
counts = []
for i, name in enumerate(hist_names):
    table = pd.read_csv(RESULTS / name / "tuned" / "kmeans_tuning_results.csv")
    chosen = table.loc[table.BestSilhouette].iloc[0]
    best.append(chosen.Silhouette)
    if i == 0:
        counts.append(17)  # E00's archived title and source configuration identify 17 inputs.
    else:
        counts.append(len(pd.read_csv(RESULTS / name / "tuned" / "selected_features.csv")))
e05_tuning = pd.read_csv(E05 / "KMeans" / "tuned" / "kmeans_tuning_results.csv")
best.append(e05_tuning.loc[e05_tuning.BestSilhouette, "Silhouette"].iloc[0])
counts.append(len(selected))
labels = [f"E{i:02d}" for i in range(6)]
feature_dir = PACKAGE / "01_feature_investigation"
pd.DataFrame({"Experiment": labels, "SelectedFeatures": counts,
              "BestKMeansSilhouette": best,
              "Population": "Fixed 5000 booking sample",
              "Caution": "Feature spaces and, for some runs, row rules differ"}).to_csv(
                  feature_dir / "feature_selection_progression.csv", index=False)
bars(feature_dir / "E00_E05_best_silhouette.png", labels, best,
     "Historical K-Means best silhouette (descriptive)", "Silhouette, fixed 5,000 sample")
line_chart(feature_dir / "feature_selection_progression.png",
           pd.DataFrame({"Experiment": range(6), "SelectedFeatures": counts}),
           "Experiment", "SelectedFeatures", None,
           "Feature selection progression: E00–E05", "Experiment number (E00–E05)", "Selected inputs")

# Algorithm visuals. Cluster colors are stable inside each algorithm.
for algorithm, stem in (("KMeans", "kmeans"), ("Agglomerative", "agglomerative"),
                        ("DBSCAN", "dbscan")):
    base = final_dir / algorithm
    visual = base / "visuals"
    tuning = pd.read_csv(base / "tuned" / f"{stem}_tuning_results.csv")
    profile = pd.read_csv(base / "analysis" / "cluster_profiles.csv")
    separation = pd.read_csv(base / "analysis" / "numerical_separation.csv")
    categories = pd.read_csv(base / "analysis" / "categorical_summary.csv")
    details = pd.read_csv(base / "analysis" / "category_details.csv")
    assignments = pd.read_csv(base / "tuned" / f"{stem}_tuned_assignments.csv")
    colors = PALETTE[algorithm]

    if algorithm == "KMeans":
        for metric, ylabel in (("Silhouette", "Silhouette, 5,000 sample"),
                               ("Davies_Bouldin", "Davies-Bouldin, 78,894 bookings"),
                               ("Inertia", "Inertia, 78,894 bookings")):
            line_chart(visual / f"{metric.lower()}_vs_k.png", tuning, "K", metric, None,
                       f"K-Means: {metric.replace('_', ' ')} vs K", "K", ylabel)
    elif algorithm == "Agglomerative":
        tuning["Combination"] = tuning.Linkage + " / " + tuning.Metric
        for metric in ("Silhouette", "Davies_Bouldin", "SmallestCluster"):
            line_chart(visual / f"{metric.lower()}_vs_k.png", tuning, "K", metric,
                       "Combination", f"Agglomerative: {metric.replace('_', ' ')} vs K",
                       "K", f"{metric.replace('_', ' ')}; 5,000 bookings")
    else:
        for metric in ("Silhouette", "Davies_Bouldin", "Clusters", "NoisePercentage",
                       "SmallestCluster"):
            population = ("nonnoise bookings; count varies by setting" if metric in
                          ("Silhouette", "Davies_Bouldin") else "5,000 fitted bookings")
            line_chart(visual / f"{metric.lower()}_vs_epsilon.png", tuning, "Epsilon", metric,
                       "MinSamples", f"DBSCAN: {metric.replace('_', ' ')} vs epsilon",
                       "Epsilon", f"{metric.replace('_', ' ')}; {population}")

    sizes = assignments.Cluster.value_counts().sort_index()
    bars(visual / "cluster_sizes.png", ["Noise" if x == -1 else f"Cluster {x}" for x in sizes.index],
         sizes.values, f"{algorithm}: selected cluster sizes", "Bookings",
         ["#777777" if x == -1 else colors(int(x) % 10) for x in sizes.index])
    bars(visual / "numerical_separation.png", separation.Feature,
         separation.SeparationRatio, f"{algorithm}: numerical separation ratios",
         "Between / total variation", rotation=35)
    bars(visual / "categorical_max_difference.png", categories.Feature,
         categories.MaxDifference, f"{algorithm}: categorical maximum differences",
         "Percentage points", rotation=35)

    numeric_features = [f for f in profile.columns if f in numeric]
    if algorithm == "DBSCAN":
        noise = pd.read_csv(base / "analysis" / "noise_profile.csv")
        profile_with_noise = pd.concat([noise, profile], ignore_index=True)
    else:
        profile_with_noise = profile
    for feature in numeric_features + ["ADR"]:
        labels2 = ["Noise" if x == -1 else f"Cluster {x}" for x in profile_with_noise.Cluster]
        title = (f"{algorithm}: ADR (post-clustering descriptive only)" if feature == "ADR"
                 else f"{algorithm}: {feature} by cluster")
        bars(visual / f"profile_numeric_{feature}.png", labels2,
             profile_with_noise[feature], title, f"Mean {feature} (original units)",
             ["#777777" if x == -1 else colors(int(x) % 10) for x in profile_with_noise.Cluster])

    # Existing category-details CSV records within-cluster percentages.
    for feature in categorical:
        part = details.loc[details.Feature == feature].copy()
        cluster_columns = [c for c in part.columns if c.startswith("Cluster ")]
        if algorithm == "DBSCAN":
            noise_ids = assignments.loc[assignments.Cluster == -1, "RowId"]
            noise_pct = source.loc[noise_ids, feature].value_counts(normalize=True).mul(100)
            part["Noise"] = part.Category.map(noise_pct).fillna(0)
            extra = noise_pct.loc[~noise_pct.index.isin(part.Category)]
            if len(extra):
                part = pd.concat([part, pd.DataFrame({"Category": extra.index,
                                                       "Noise": extra.values})], ignore_index=True)
                part[cluster_columns] = part[cluster_columns].fillna(0)
            cluster_columns = ["Noise"] + cluster_columns
        part["Peak"] = part[cluster_columns].max(axis=1)
        top = part.nlargest(10, "Peak")
        remainder = part.loc[~part.index.isin(top.index), cluster_columns].sum()
        names = top.Category.astype(str).tolist() + (["Other categories"] if len(part) > 10 else [])
        series = {}
        for column in cluster_columns:
            values = top[column].fillna(0).tolist()
            if len(part) > 10:
                values.append(remainder[column])
            series[column] = values
        grouped_bars(visual / f"profile_categorical_{feature}.png", names, series,
                     f"{algorithm}: {feature} within-cluster shares",
                     "Within-cluster percent (top 10 + other)",
                     plt.get_cmap("tab10") if algorithm == "DBSCAN" else colors)

# Final comparison visuals retain the population labels from the saved workbook.
comparison_dir = PACKAGE / "05_final_comparison"
summary = pd.ExcelFile(PACKAGE / "experiment_summary.xlsx")
baseline = pd.read_excel(summary, "Baseline vs Tuned")
era = pd.read_excel(summary, "E04 vs E05")
performance = pd.read_csv(comparison_dir / "performance_comparison.csv")
ari = pd.read_csv(comparison_dir / "ari_results.csv")
sizes = pd.read_csv(comparison_dir / "cluster_sizes.csv")
for metric in ("Silhouette", "Davies_Bouldin"):
    pivot = baseline.pivot(index="Algorithm", columns="Stage", values=metric).reindex(
        ["KMeans", "Agglomerative", "DBSCAN"])
    grouped_bars(comparison_dir / f"baseline_vs_tuned_{metric.lower()}.png", pivot.index,
                 {stage: pivot[stage] for stage in ("Baseline", "Tuned")},
                 f"Baseline vs tuned {metric.replace('_', ' ')} (see populations)", metric,
                 plt.get_cmap("Set2"))
    pivot = era.pivot(index="Algorithm", columns="Experiment", values=metric).reindex(
        ["KMeans", "Agglomerative", "DBSCAN"])
    grouped_bars(comparison_dir / f"E04_vs_E05_{metric.lower()}.png", pivot.index,
                 {stage: pivot[stage] for stage in ("E04 counterpart", "E05")},
                 f"E04 vs E05 {metric.replace('_', ' ')} (different feature spaces)", metric,
                 plt.get_cmap("Set2"))
    bars(comparison_dir / f"final_{metric.lower()}.png", performance.Algorithm,
         performance[metric], f"Final {metric.replace('_', ' ')}: 4,946 matched nonnoise bookings",
         metric, [PALETTE[x](0) for x in performance.Algorithm])
bars(comparison_dir / "adjusted_rand_index.png", ari.Comparison, ari.ARI,
     "Adjusted Rand Index: 4,946 matched nonnoise bookings", "ARI", rotation=25)
size_pivot = sizes.pivot(index="Cluster", columns="Algorithm", values="Bookings").fillna(0)
for algorithm in ("KMeans", "Agglomerative", "DBSCAN"):
    bars(comparison_dir / f"cluster_sizes_{algorithm.lower()}.png",
         ["Noise" if x == -1 else f"Cluster {x}" for x in size_pivot.index],
         size_pivot[algorithm], f"{algorithm}: cluster sizes on matched 5,000 bookings",
         "Bookings", PALETTE[algorithm](0))
fig, axes = plt.subplots(1, 3, figsize=(15, 5), sharey=True)
for ax, algorithm in zip(axes, ("KMeans", "Agglomerative", "DBSCAN")):
    part = sizes.loc[sizes.Algorithm == algorithm].sort_values("Cluster")
    ax.bar(["Noise" if x == -1 else str(x) for x in part.Cluster], part.Bookings,
           color=["#777777" if x == -1 else PALETTE[algorithm](int(x) % 10)
                  for x in part.Cluster])
    ax.set_title(algorithm)
    ax.set_xlabel("Cluster")
axes[0].set_ylabel("Bookings")
fig.suptitle("Selected cluster sizes: matched 5,000 bookings")
fig.tight_layout()
fig.savefig(comparison_dir / "cluster_size_distribution_comparison.png", dpi=300)
plt.close(fig)

# Verification and source code; subprocesses only read E05 artifacts and test inputs.
verification = PACKAGE / "06_verification"
verification.mkdir()
commands = {
    "preprocessing_tests.txt": [sys.executable, "-m", "unittest", "discover", "-s", "tests", "-p", "test_*.py", "-q"],
    "artifact_verification.txt": [sys.executable, "-m", "src.clustering.verify_artifacts"],
}
for filename, command in commands.items():
    result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True)
    (verification / filename).write_text("Command: " + " ".join(command) + "\nExit code: " +
                                         str(result.returncode) + "\n\n" + result.stdout + result.stderr,
                                         encoding="utf-8")
    if result.returncode:
        raise RuntimeError(f"Verification failed: {filename}")
shutil.copytree(ROOT / "artifacts" / "clustering" / "E05_reduced_11_features",
                verification / "E05_model_artifacts")
source_dir = PACKAGE / "07_source_code"
shutil.copytree(ROOT / "src" / "clustering", source_dir / "src" / "clustering",
                ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
shutil.copytree(ROOT / "src" / "preprocessing", source_dir / "src" / "preprocessing",
                ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
shutil.copytree(ROOT / "src" / "data", source_dir / "src" / "data",
                ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
shutil.copytree(ROOT / "tests", source_dir / "tests",
                ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
shutil.copy2(ROOT / "requirements.txt", source_dir / "requirements.txt")
(source_dir / "data").mkdir()
shutil.copy2(ROOT / "data" / "H2.csv", source_dir / "data" / "H2.csv")
shutil.copy2(ROOT / "data" / "split_membership.csv", source_dir / "data" / "split_membership.csv")

boundary = ["E05 selected features and fitted preprocessors exclude ADR.",
            "Tuning scripts remove REMOVED_FEATURES before fitting and scoring; ADR is in REMOVED_FEATURES.",
            "ADR is joined to saved assignments only in the profile scripts after selection.",
            "Selected features: " + ", ".join(selected)]
(verification / "adr_boundary.txt").write_text("\n".join(boundary) + "\n", encoding="utf-8")
(PACKAGE / "02_historical_experiments" / "missing_results.txt").write_text(
    "E01–E04 K-Means baseline outputs are not present in the source results.\n"
    "E01 K-Means analysis/profile outputs are not present.\n"
    "E00–E03 do not contain Agglomerative or DBSCAN experiment outputs.\n"
    "All available historical files were copied without filling these gaps.\n", encoding="utf-8")

readme = """# Clustering report package

E05_reduced_11_features is the final experiment. E00–E04 are historical results.
All charts are 300 DPI PNGs made from saved CSVs and, for sampling, the saved
E04 workbook and source CSV. No model was trained while building this package.

## Folder index

- `01_feature_investigation/`: candidate-feature evidence and E00–E05 progression.
- `02_historical_experiments/E00/`–`E04/`: copied original outputs; E04 also holds
  its separate 12-feature Agglomerative and DBSCAN runs and comparison.
- `03_sampling_analysis/`: original E04 workbook and E05 sample diagnostics.
- `04_E05_final_experiment/`: copied E05 outputs plus per-algorithm `visuals/`.
- `05_final_comparison/`: copied comparisons and report charts.
- `06_verification/`: test and artifact logs, plus copied E05 fitted artifacts.
- `07_source_code/`: clustering, preprocessing, data loader and test source,
  requirements, and source CSVs needed for reproduction.
- `experiment_summary.xlsx`: baseline/tuned, E04/E05, parameters and final results.

## Interpretation

K-Means fits 78,894 eligible bookings, with silhouette on a fixed 5,000 sample
and Davies-Bouldin on all fitted bookings. Agglomerative fits and scores the
fixed 5,000 sample. DBSCAN fits 5,000 and scores assigned nonnoise bookings.
Final comparison metrics and ARI use 4,946 matched bookings after excluding
54 DBSCAN noise bookings. Excluding noise may favor DBSCAN. E04 and E05 use
different feature spaces; their score differences are descriptive, not a
controlled comparison of clustering quality. Historical E02 and E03 also use
different row/feature choices. ADR charts are post-clustering descriptions only.

Categorical charts show within-cluster percentages. They display the ten
categories with the highest share in any cluster and aggregate the rest as
`Other categories`. DBSCAN noise percentages are calculated from saved noise
assignments and source rows; the original profile CSV contains only its modal
categories. Some historical runs have no baseline or profile exports; the
package contains every available original file and does not invent them.

## Reproduce

From the project root, see `07_source_code/src/clustering/clustering_README.md`
for the exact E05 experiment commands and configuration. To rebuild this package
after placing `src/`, `data/`, `outputs/`, and `artifacts/` at the project root:

```powershell
python -m src.clustering.build_report_package
```

The builder stops if a package or ZIP already exists, protecting earlier copies.
"""
(PACKAGE / "README.md").write_text(readme, encoding="utf-8")

with zipfile.ZipFile(ZIP, "x", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
    for path in PACKAGE.rglob("*"):
        if path.is_file():
            archive.write(path, Path(PACKAGE.name) / path.relative_to(PACKAGE))
print(f"Created {PACKAGE} and {ZIP}")
