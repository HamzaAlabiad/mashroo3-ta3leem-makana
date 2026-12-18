# City Hotel booking analytics

**CSE382 · Team 62**

[GitHub repository](https://github.com/HamzaAlabiad/mashroo3-ta3leem-makana)

Submitted commit SHA in the exported ZIP — `$Format:%H$`

The Streamlit dashboard estimates the daily rate and cancellation probability for a booking. It also lets you explore historical demand, compare model results and inspect booking segments. The project uses the City Hotel dataset (H2) only.

## Run the dashboard on Windows

Extract the entire ZIP to a short path such as `C:\CityHotel`. Open PowerShell in the directory containing `app.py` and `requirements.txt`. Use 64-bit Python 3.14. Run each command separately and stop if any command fails.

### 1. Install dependencies once

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
```

### 2. Build both prediction pipelines once

```powershell
.\.venv\Scripts\python.exe main.py train --model catboost --variant tuned
.\.venv\Scripts\python.exe -m scripts.build_milestone2_artifact
```

Allow several minutes on CPU. CatBoost fits on training bookings and checks the saved validation confusion matrix. The ADR Random Forest uses the frozen selection and fits on training plus validation. Neither command scores the final test set. Keep the following files locally for the live demo.

| Pipeline | Local file |
|---|---|
| Cancellation | `artifacts/classification/cli/catboost_tuned.joblib` |
| Daily rate | `outputs/artifacts/milestone2_final_pipeline.joblib` |

### 3. Launch the application

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Open the local URL printed by Streamlit, usually [localhost:8501](http://localhost:8501). Select **Reservation Insights**, choose Sample 01 and click **Estimate reservation**. Both estimates should appear. Change the lead time and compare scenarios. Stop the server with Ctrl+C. Later launches only need step 3 while the two files remain available.

| Page | What to inspect |
|---|---|
| Overview | Booking volume, rates, cancellation rate and channel mix |
| Booking Analytics | Training data, distributions, guest history and data quality |
| Reservation Insights | Edit 20 fields, run both saved pipelines and compare estimates |
| Guest Segments | Switch between E05 and E04, explore profiles, PCA maps and the hierarchy |
| Model Performance | Compare regression and classification metrics and dimensionality reduction |
| Model Optimization | Inspect recorded trials, ranking criteria and chosen settings for all three tasks |

The dashboard loads saved results and local predictors. If estimates are unavailable, check the two paths above, rerun step 2 and restart Streamlit. Only load artifacts you generated or trust.

## Team and contributions

| Member | GitHub | Contributions |
|---|---|---|
| Hamza Alabiad | [HamzaAlabiad](https://github.com/HamzaAlabiad) | H2 verification, grouped splits, EDA, dashboard navigation, styling and analytics |
| Ahmed Medhat | [ahmed-2114](https://github.com/ahmed-2114) | Shared preprocessing, feature policies, inference, comparison pages and dashboard checks |
| Nada Morgan | [nada-morgan7](https://github.com/nada-morgan7) | ADR models, optimization, PCA, evaluation and saved inference |
| Abdullah Youssef | [Abdullah-Youssef12](https://github.com/Abdullah-Youssef12) | Cancellation models, optimization, PCA/LDA, evaluation, CLI and team integration |
| Youssef Khaled | [yousef604](https://github.com/yousef604) | Clustering studies, optimization, segmentation profiles and comparisons |

## Repository guide

| Path | Purpose |
|---|---|
| `app.py`, `.streamlit/`, `src/gui/` | Dashboard entry point, settings and pages |
| `main.py`, `examples/bookings/` | Classification CLI and 20 synthetic bookings |
| `data/`, `src/data/`, `src/preprocessing/` | H2, saved membership, analysis and shared transformations |
| `src/regression/`, `src/classification/`, `src/clustering/` | Task-specific experiments and evaluation |
| `scripts/`, `tests/` | Regression commands and automated checks |
| `outputs/`, `docs/` | Recorded tables, figures and supporting documentation |

## Dataset

The original **City Hotel (H2)** dataset is included at `data/H2.csv`.

- **Bookings:** 79,330
- **Original columns:** 31
- **Arrival coverage:** 1 July 2015 to 31 August 2017

### Load and verify

After setting up the Python environment, run this command from the repository folder:

```powershell
.\.venv\Scripts\python.exe src/data/load_data.py
```

The loader checks the dataset dimensions, original column names, and arrival-date coverage. It trims surrounding whitespace and parses numeric/date values in memory.

`Children` values recorded as `NA` become missing values. `Agent` and `Company` remain categorical identifiers, with `NULL` preserved as a not-applicable category.

The loader does not modify the original CSV, fill missing values with estimates, encode categories, or scale features.

## Data Split Strategy

Regression and classification share a reproducible training/validation/test assignment.

Identical rows are grouped using all 31 loaded columns. All bookings are retained, and each group stays entirely within one partition.

Two-stage `GroupShuffleSplit` uses a fixed random seed of **42**. The target proportions are **70% training, 15% validation, and 15% test by groups**. Different group sizes produce these actual booking proportions:

| Partition  | Bookings |  Share |
| ---------- | -------: | -----: |
| Training   |   55,299 | 69.71% |
| Validation |   11,966 | 15.08% |
| Final test |   12,065 | 15.21% |

Use the included membership for the demo. To reproduce the split separately in a working copy, run the following.

```powershell
.\.venv\Scripts\python.exe -m src.data.split_data
```

Membership is saved in `data/split_membership.csv`:

- `RowId`: the booking’s zero-based position in the original dataset.
- `DuplicateGroup`: the identical-row group identifier.
- `Split`: `train`, `validation`, or `test`.

## Exploratory Data Analysis (EDA)

EDA is implemented in `src/data/eda.py`. It uses the **55,299 training bookings** selected through `data/split_membership.csv`. Validation and final test records are excluded from the exploratory summaries and plots.

### Run EDA

Use the saved membership and run the following from the repository root.

```powershell
.\.venv\Scripts\python.exe -m src.data.eda
```

The command generates seven CSV tables and six PNG figures in `outputs/`. Running it again regenerates these analysis outputs.

### Summary tables

| File | Contents |
|---|---|
| `training_data_summary.csv` | Types, missing-value counts and percentages, cardinality, and literal `NULL` counts for all 31 columns. |
| `training_numeric_summary.csv` | Minimum, Q1, median, mean, Q3, and maximum for numerically stored columns. |
| `training_quality_checks.csv` | Counts of zero ADR, zero total guests, zero total nights, and unknown total guests. |
| `training_duplicate_summary.csv` | Distinct-row and repeated-record counts. |
| `training_category_frequencies.csv` | Category counts and percentages for text columns and the two binary fields. |
| `training_extreme_records.csv` | Three largest training records for each of ADR, LeadTime, and Babies, with source row IDs and booking context. |
| `training_lead_time_relationships.csv` | Booking counts, median ADR, and cancellation percentages across four LeadTime bands. |

### Figures

- `training_adr_histogram.png`: full-range ADR distribution and a display-only zoom through the training 99th percentile.
- `training_leadtime_histogram.png`: LeadTime distribution.
- `training_meal_categories.png`: Meal frequencies.
- `training_market_segment_categories.png`: MarketSegment frequencies.
- `training_customer_type_categories.png`: CustomerType frequencies.
- `training_lead_time_relationships.png`: median ADR and cancellation percentage by LeadTime band.

### Main findings

- Training data contains two recognized missing `Children` values and 21 literal `NULL` entries in `Country`. The Country entries require an explicit interpretation and handling decision.
- `Agent` and `Company` retain literal `NULL` as the documented not-applicable category.
- There are 37,398 distinct training rows and 17,901 additional matching records. All bookings are retained, with identical-row groups kept within one partition.
- Unusual records include ADR of 5,400 and Babies values of 10 and 9. These are flagged for review without automatic removal or replacement.
- Cancellation class balance is 58.47% not canceled and 41.53% canceled.
- Cancellation percentages increase across the selected LeadTime bands, from 22.08% for 0–30 days to 64.16% for 181+ days. This is a descriptive association, not a causal conclusion.

EDA preserves the original dataset and saved split membership. The ADR zoom and LeadTime bands are presentation choices; they do not change the model inputs. Missing-value handling, encoding, scaling, and task-specific feature decisions belong to the subsequent preprocessing work.

## ADR Regression — Milestone 2

Ridge, Random Forest, and HistGradientBoosting regressors were evaluated before and after bounded hyperparameter searches, with the Milestone 1 Ordinary Least Squares result retained as a reference. All models reuse the shared 20-feature, recorded pre-arrival preprocessing policy; learned transformations are fitted inside each three-fold `GroupKFold` split so duplicate bookings cannot cross folds. Selection used validation MAE, with RMSE and R² only as tie-breakers. The untuned Random Forest was selected because it achieved the best validation result (MAE **11.43**, RMSE **19.83**, R² **0.7492**); tuning did not improve it, and this negative result is retained rather than optimized against the final test set.

| Candidate | Validation MAE | Validation RMSE | Validation R² |
|---|---:|---:|---:|
| OLS reference | 15.94 | 23.55 | 0.6463 |
| Ridge baseline | 15.93 | 23.59 | 0.6453 |
| Ridge tuned | 15.92 | 23.58 | 0.6455 |
| Random Forest baseline | **11.43** | **19.83** | **0.7492** |
| Random Forest tuned | 12.21 | 20.42 | 0.7340 |
| HistGradientBoosting baseline | 12.45 | 20.24 | 0.7387 |
| HistGradientBoosting tuned | 12.37 | 19.91 | 0.7472 |

For PCA, a 95% retained-variance threshold was chosen to preserve most of the information in the prepared feature matrix while still allowing dimensionality reduction. It retained 95.02% of transformed variance in 525 components, but worsened validation MAE for Ridge from 15.93 to 19.64 and Random Forest from 11.43 to 13.50, so the original representation was kept. After model choice was frozen, the selected pipeline was fitted once on combined training and validation data and evaluated once on the untouched test partition: MAE **11.86**, RMSE **20.02**, and R² **0.7438**. The close validation/test scores support stable generalization on this split, although large ADR values and zero-ADR records still produce heavy-tailed residuals. Serialized models remain local and excluded from Git; tracked JSON/CSV records and figures preserve the experiment evidence.

For optional experiment reproduction, use a separate working copy. The first two commands rerun costly searches and write results. The last two rebuild and query the frozen model.

```powershell
.\.venv\Scripts\python.exe -m scripts.run_milestone2
.\.venv\Scripts\python.exe -m scripts.run_regression_pca
.\.venv\Scripts\python.exe -m scripts.build_milestone2_artifact
.\.venv\Scripts\python.exe -m scripts.predict_milestone2 --input outputs/artifacts/milestone2_inference_example.json --show-results
```

The final-test command is intentionally not part of this reproduction sequence because that evaluation has already been completed and its runner blocks repetition. Full search spaces, best parameters, runtimes, metrics, and selection evidence are recorded in `outputs/regression/milestone2_validation_results.json`, `milestone2_pca_results.json`, and `milestone2_final_results.json`.

The regression prediction point, leakage decisions, methodological rationale, and academic sources are documented in [`docs/feature-decisions.md`](docs/feature-decisions.md).

## Cancellation classification

The four families are Logistic Regression, Decision Tree, Random Forest and CatBoost. The 11 configurations include four baselines, four tuned versions, two PCA runs and Logistic Regression with LDA. The selected CatBoost pipeline predicts cancellation when the class-1 probability exceeds 0.5. Its validation F1 is 81.16%. Earlier experiments accessed the same test partition, so the recorded test comparison is historical evidence.

Read saved results and predict a sample after building the classifier.

```powershell
.\.venv\Scripts\python.exe main.py compare --split validation
.\.venv\Scripts\python.exe main.py compare --split test --details
.\.venv\Scripts\python.exe main.py tuning --model catboost
.\.venv\Scripts\python.exe main.py predict --example 01
```

For optional five-fold experiments, each model package supports `baseline --train` and `tuned --tune`. The following PowerShell commands rerun the searches and dimensionality comparisons. Allow extra CPU time. The dashboard uses recorded results and does not need these runs.

```powershell
$python = ".\.venv\Scripts\python.exe"
foreach ($model in "logistic_regression","decision_tree","random_forest","catboost") {
    & $python -m "src.classification.$model.baseline" --train
    & $python -m "src.classification.$model.tuned" --tune
}
& $python -m src.classification.logistic_regression.pca --train
& $python -m src.classification.logistic_regression.lda --train
& $python -m src.classification.random_forest.pca --train
```

## Historical booking segmentation

[Reproduce the E05 study](src/clustering/clustering_README.md) with the shared preprocessing utilities. Tuned K-Means groups 78,894 bookings into four segments using 11 fields. The default clustering inputs exclude ADR and cancellation. E05 joins ADR after fitting for profile summaries. Both E04 and E05 retain the historical exclusion of row 8455 for its unusual price.

E04 includes ADR and remains available under the original output paths. The two studies use different feature spaces. Excluding DBSCAN noise leaves 4,936 matched bookings for E04 and 4,946 for E05. Compare the methods within each study.

## Verification and packaging

Run the following from the project root after building both predictors. The first command regenerates the OLS reference outputs for the regression integration tests. Use a working copy if you need to preserve the original figures.

```powershell
.\.venv\Scripts\python.exe -m scripts.run_milestone1
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Check for failures and skipped artifact tests. For clustering artifact checks follow the E05 reproduction steps linked above. The dashboard can display both historical studies using the recorded outputs alone.

From a clean Git checkout containing the release files, export the committed revision with Git. Run this command again after committing the final report.

```powershell
git status --short
git rev-parse HEAD
git archive --format=zip --prefix=CityHotel/ --output=../CSE382_Team62.zip HEAD
```

Git replaces the revision placeholder in this README and `REVISION` during export. Verify both against the printed SHA. The archive works without Git installed. A manually copied directory without a stamp records an unknown revision. Keep fitted pipelines, environments and Git metadata outside the ZIP. Extract the archive into an empty folder and repeat the setup, prediction and test steps before delivery.
