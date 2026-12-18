# مشروع تعليم مكنة
### CSE382 — Team 62

Repository: [HamzaAlabiad/mashroo3-ta3leem-makana](https://github.com/HamzaAlabiad/mashroo3-ta3leem-makana)

A machine learning project using the **City Hotel (H2)** booking dataset for:

- **Regression:** Predicting Average Daily Rate (`ADR`).
- **Classification:** Predicting booking cancellation (`IsCanceled`).
- **Clustering:** Discovering groups of similar bookings.

## Team

| Member | GitHub account | Milestone 1 responsibility |
|---|---|---|
| Hamza Alabiad | [HamzaAlabiad](https://github.com/HamzaAlabiad) | Project and environment setup, H2 loading and verification, reproducible data splitting, EDA, and documentation of this work. |
| Ahmed Medhat | [ahmed-2114](https://github.com/ahmed-2114) | Task-specific prediction/analysis points, feature decisions and leakage audit, reusable preprocessing, and documentation of this work. |
| Nada Morgan | [nada-morgan7](https://github.com/nada-morgan7) | Regression baseline, evaluation, interpretation, and documentation. |
| Abdullah Youssef | [Abdullah-Youssef12](https://github.com/Abdullah-Youssef12) | Classification baseline, evaluation, interpretation, and documentation. |
| Youssef Khaled | [yousef604](https://github.com/yousef604) | Clustering baseline, evaluation, interpretation, and documentation. |

## Current Status

The shared data and preprocessing modules support ADR regression, cancellation classification and historical booking segmentation. Fitted models are generated locally. The application is being integrated separately.

## Environment Setup (Windows)

Use **Python 3.14**.

Open a terminal in the repository folder containing `README.md` and `requirements.txt`, then run:

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

The first command creates an isolated Python environment. The second installs the exact library versions recorded in `requirements.txt`, including their supporting dependencies.

The core libraries are:

- **pandas:** loading and inspecting booking data.
- **NumPy:** numerical calculations.
- **Matplotlib:** plots and figures.
- **scikit-learn:** splitting, preprocessing, machine learning, and evaluation.

Each team member creates their own `.venv`. This folder is ignored by Git and should not be uploaded or included in the submission ZIP.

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

Run from the repository folder:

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

After setting up the environment and generating the split membership as described above, run from the repository folder:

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

Run the validation comparison, PCA comparison, artifact rebuild, and saved-model inference from the repository root:

```powershell
.\.venv\Scripts\python.exe -m scripts.run_milestone2
.\.venv\Scripts\python.exe -m scripts.run_regression_pca
.\.venv\Scripts\python.exe -m scripts.build_milestone2_artifact
.\.venv\Scripts\python.exe -m scripts.predict_milestone2 --input outputs/artifacts/milestone2_inference_example.json --show-results
```

The final-test command is intentionally not part of this reproduction sequence because that evaluation has already been completed and its runner blocks repetition. Full search spaces, best parameters, runtimes, metrics, and selection evidence are recorded in `outputs/regression/milestone2_validation_results.json`, `milestone2_pca_results.json`, and `milestone2_final_results.json`.

The regression prediction point, leakage decisions, methodological rationale, and academic sources are documented in [`docs/feature-decisions.md`](docs/feature-decisions.md).

## Cancellation classification

The original Logistic Regression baseline achieved 81.42% validation accuracy and 76.81% cancellation F1. The saved comparison covers 11 configurations, including the selected tuned CatBoost classifier. These commands read the recorded results.

```powershell
python main.py compare --split validation
python main.py compare --split test
```

## Historical booking segmentation

[Reproduce the E05 study](src/clustering/clustering_README.md) with the shared preprocessing utilities. Tuned K-Means groups 78,894 bookings into four segments using 11 fields. The default clustering inputs exclude ADR and cancellation. E05 joins ADR after fitting for profile summaries. Both E04 and E05 retain the historical exclusion of row 8455 for its unusual price.

E04 includes ADR and remains available under the original output paths. The two studies use different feature spaces. Excluding DBSCAN noise leaves 4,936 matched bookings for E04 and 4,946 for E05. Compare the methods within each study.

Run `python -m unittest discover -s tests -v` from the repository root. For artifact checks first run `python -m scripts.run_milestone1` and the E05 reproduction steps. Keep fitted artifacts out of the submission.
