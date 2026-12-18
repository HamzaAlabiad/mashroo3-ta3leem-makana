# Complete ADR Regression Technical Documentation

**Project:** CSE382 Hotel Booking Demand Analysis  
**Component:** Average Daily Rate (ADR) regression  
**Dataset:** H2 hotel bookings only  
**Implemented by:** Nada Morgan  
**Status:** Milestones 1 and 2 complete; protected final test evaluated once

> **Evidence boundary.** This document describes the implementation and saved evidence that exist in this repository. It does not claim perfect accuracy, causal effects, deployment readiness, or global optimality. The numerical conclusions apply to the repository's frozen H2 split and recorded software environment. The final test set was not reopened while preparing this documentation.

## Contents

1. [Problem definition and project context](#1-problem-definition-and-project-context)
2. [Official rubric requirements and compliance](#2-official-rubric-requirements-and-compliance)
3. [H2 data semantics, prediction point, target, and features](#3-h2-data-semantics-prediction-point-target-and-features)
4. [Preprocessing architecture](#4-preprocessing-architecture)
5. [Data splitting, provenance, and leakage prevention](#5-data-splitting-provenance-and-leakage-prevention)
6. [Regression codebase walkthrough](#6-regression-codebase-walkthrough)
7. [Milestone 1 OLS baseline](#7-milestone-1-ols-baseline)
8. [Ridge Regression](#8-ridge-regression)
9. [Random Forest Regression](#9-random-forest-regression)
10. [Histogram Gradient Boosting](#10-histogram-gradient-boosting)
11. [Hyperparameter search and model selection](#11-hyperparameter-search-and-model-selection)
12. [PCA experiments](#12-pca-experiments)
13. [Metrics and diagnostic methods](#13-metrics-and-diagnostic-methods)
14. [Complete validation results and interpretation](#14-complete-validation-results-and-interpretation)
15. [Frozen final evaluation and generalization](#15-frozen-final-evaluation-and-generalization)
16. [Saved artifacts and inference](#16-saved-artifacts-and-inference)
17. [Automated verification and test coverage](#17-automated-verification-and-test-coverage)
18. [Academic and official-documentation foundations](#18-academic-and-official-documentation-foundations)
19. [Final rubric traceability matrix](#19-final-rubric-traceability-matrix)
20. [Teaching-assistant questions and defensible answers](#20-teaching-assistant-questions-and-defensible-answers)

---

## 1. Problem definition and project context

The CSE382 project requires three machine-learning tasks on the H2 hotel-booking dataset. This document is intentionally limited to the **regression task**: predicting ADR. It does not describe or evaluate the classification and clustering solutions.

### 1.1 Prediction task

For each H2 booking row, the model estimates the `ADR` value from a fixed set of booking attributes that are defensible at the recorded pre-arrival snapshot. Formally, for features \(x_i\) and observed target \(y_i\), the learned regressor produces

\[
\hat y_i = f(x_i), \qquad y_i = \operatorname{ADR}_i.
\]

The original H2 data paper defines ADR as the sum of lodging transactions divided by the number of staying nights. The dataset contains canceled as well as non-canceled reservations. Therefore, the target is the **recorded booking ADR** and must not be described as guaranteed realized revenue, final cash collected, or room profit. Records with zero ADR or zero nights are intentionally retained because they are part of the supplied H2 population and their removal was not justified by the official project specification.

### 1.2 Experimental progression

The implementation follows a controlled progression:

1. Establish a transparent OLS baseline and constant dummy comparisons.
2. Add Ridge, Random Forest, and HistGradientBoosting model families.
3. Tune the three Milestone 2 families on group-aware training folds while evaluating candidates on the untouched validation partition.
4. Compare PCA and non-PCA representations without consulting the final test set.
5. Freeze the lowest-validation-MAE configuration, refit it on training plus validation rows, and evaluate the final test partition once.
6. Save the complete preprocessing-and-model pipeline and verify inference after reload.

This structure separates engineering correctness, model selection, and final performance estimation. A better result from an additional model after finalization would require a new experiment protocol; it must not be used to revise the already reported final result.

### 1.3 Reproducibility controls

The split seed, model seeds, feature schema, search spaces, selection rule, metrics, artifact format, and result files are stored in source or JSON. Dependencies are pinned in `requirements.txt`, and the repository specifies Python 3.14. Random Forest and HistGradientBoosting use `random_state=42`; the group split also uses seed 42. The artifact schema requires all 20 approved feature names exactly, although input column order is normalized before prediction.

---

## 2. Official rubric requirements and compliance

The authoritative requirements are in `CSE382_Project_Description_Milestones.pdf`. The table distinguishes explicit course requirements from engineering safeguards added by this implementation.

| PDF requirement | Location in PDF | Regression evidence | Status |
|---|---|---|---|
| Use the H2 dataset with 79,330 rows and 31 variables | pp. 1–3 | `src/data/load_data.py`, lines 6–18 and 32–89 validate the exact schema and shape | Satisfied |
| Define Task A as ADR regression and state a prediction point | p. 4 | `src/preprocessing/features.py`, lines 3–6; this document §3 | Satisfied |
| Create train/validation/test partitions | pp. 4–5 | `src/data/split_data.py`, lines 12–57; 55,299 / 11,966 / 12,065 rows | Satisfied |
| Fit transformations without data leakage | pp. 4–5, 9, 12 | Pipelines fit on training/fold data; explicit test loader; group-overlap audits | Satisfied |
| Compare at least three regression models, including ensemble/boosting | pp. 4–7 | OLS, Ridge, Random Forest, HistGradientBoosting | Satisfied |
| Provide baseline and tuned variants for the Milestone 2 models | p. 7 | `src/regression/train_milestone2.py`; saved comparison records | Satisfied |
| Tune without using the final test partition | pp. 5, 7, 12 | Search functions accept training groups; validation JSON has no test metrics | Satisfied |
| Report MAE, MSE, RMSE, and R² | p. 5 | `src/regression/evaluation.py`, lines 12–26; all result JSON files | Satisfied |
| Evaluate PCA and report explained variance/components | p. 6 | 95% threshold, 525 components, 95.0162% variance; §12 | Satisfied |
| Compare supervised performance with and without PCA | p. 6 | Ridge and Random Forest comparisons; §12 | Satisfied |
| Select using validation/CV, then evaluate final test | pp. 5, 7, 10, 12 | MAE-first selection; one final evaluation | Satisfied |
| Save fitted preprocessing/model artifacts and load them for inference | pp. 2, 8–10, 12 | `src/regression/artifact.py`; CLI prediction scripts; reload checks | Satisfied |
| Provide an ADR prediction application; CLI is acceptable | p. 8 | `scripts/predict_milestone1.py`, `scripts/predict_milestone2.py` | Satisfied |
| Include plots, results, commands, and reproducibility evidence | pp. 9–10 | Tracked JSON/CSV/PNG outputs, README commands, this documentation | Satisfied |
| Keep large generated artifacts outside the submission ZIP | pp. 9–10 | `.gitignore` excludes `outputs/artifacts/` | Satisfied |

Additional safeguards—not separate rubric mandates—include immutable source signatures, exact-duplicate group splitting, strict feature-schema validation, JSON-selection hashes, artifact reload equivalence, and a guard against overwriting the recorded final result. They strengthen the evidence but do not redefine the course rubric.

---

## 3. H2 data semantics, prediction point, target, and features

### 3.1 Dataset authority

The loader enforces the published H2 structure: 79,330 observations and 31 columns. It converts `Children` and `ADR` to numeric values, parses date-related fields, and validates the expected arrival-date coverage. The original publication is the authority for field meanings; model-specific interpretations in this repository are deliberately conservative when operational timing is unclear.

### 3.2 Prediction point

The approved point is the **recorded pre-arrival booking snapshot**, consistent with the H2 publication's description of updating variables from booking change logs up to the day before arrival when such information was available. This is not synonymous with the instant the booking was created. A feature is included only when it is defensible as part of the recorded pre-arrival state and does not directly encode cancellation outcome, final reservation status, a later room assignment, or intervening operational changes.

This prediction point has two implications:

- Canceled rows remain valid target-bearing records because the dataset includes them and ADR is recorded for the booking.
- The model is retrospective with respect to the published snapshot. A real production system would need to reproduce exactly which fields are available, and with which definitions, at its own scoring time.

### 3.3 Target

`REGRESSION_TARGET = "ADR"` is declared in `src/preprocessing/features.py`, line 6, and re-exported in `src/regression/constants.py`. The target is never included in the model matrix. Target rows must be numeric and finite before fitting or scoring.

### 3.4 Approved feature schema

The exact inference schema contains 20 columns. Each is listed separately because accepting a broader dataframe and silently selecting columns would make leakage audits and deployed inference less reliable.

| Feature | Type | Use at pre-arrival snapshot | Processing |
|---|---|---|---|
| `LeadTime` | Numerical | Time from booking entry to arrival | Preserved |
| `StaysInWeekendNights` | Numerical | Planned weekend-night count | Preserved |
| `StaysInWeekNights` | Numerical | Planned weekday-night count | Preserved |
| `Adults` | Numerical | Recorded adult count | Preserved |
| `Children` | Numerical | Recorded child count | Training-median imputation |
| `Babies` | Numerical | Recorded infant count | Preserved, including documented extremes |
| `PreviousCancellations` | Numerical | Historical customer behavior | Preserved |
| `PreviousBookingsNotCanceled` | Numerical | Historical customer behavior | Preserved |
| `RequiredCarParkingSpaces` | Numerical | Recorded booking request | Preserved |
| `TotalOfSpecialRequests` | Numerical | Recorded booking requests | Preserved |
| `ArrivalDateMonth` | Categorical | Planned arrival month | Explicit categorical encoding |
| `Meal` | Categorical | Booked meal package | Explicit categorical encoding |
| `Country` | Categorical | Recorded customer country | Missing becomes `Unknown` |
| `MarketSegment` | Categorical | Market classification | Explicit categorical encoding |
| `DistributionChannel` | Categorical | Booking channel | Explicit categorical encoding |
| `IsRepeatedGuest` | Categorical | Customer-history flag | Encoded as a category |
| `ReservedRoomType` | Categorical | Room type requested before assignment | Explicit categorical encoding |
| `Agent` | Categorical | Booking agent identifier | Missing becomes `Not applicable` |
| `Company` | Categorical | Company identifier | Missing becomes `Not applicable` |
| `CustomerType` | Categorical | Recorded customer category | Explicit categorical encoding |

The feature constants are defined in `src/preprocessing/features.py`, lines 9–33. The regression module imports that shared declaration instead of maintaining a second schema.

### 3.5 Exclusions and leakage rationale

`src/regression/constants.py`, lines 27–41 records both excluded later/outcome fields and conservatively deferred calendar identifiers.

| Excluded field | Risk at the chosen prediction point |
|---|---|
| `IsCanceled` | Direct outcome indicator; it would reveal a later booking outcome |
| `ReservationStatus` | Final/updated status directly encodes outcome state |
| `ReservationStatusDate` | Date tied to the status outcome; also exposes post-booking timing |
| `AssignedRoomType` | May reflect operational allocation or post-booking changes; can differ from the requested room |
| `BookingChanges` | Counts changes accumulated after booking creation and may contain later information |
| `DepositType` | Could reflect payment/cancellation policy interactions whose timing is not established for the snapshot |
| `DaysInWaitingList` | Accumulates waiting-list duration and is unsafe unless scoring time is defined after that period |
| `ArrivalDateYear` | Deferred because the calendar availability/role was not required and temporal drift was not modeled |
| `ArrivalDateWeekNumber` | Deferred to avoid fragile high-resolution calendar identifiers |
| `ArrivalDateDayOfMonth` | Deferred to avoid a date identifier whose operational benefit was not justified |

The last three are not inherently target leakage. They are **safe-but-deferred** fields: a conservative scope decision that reduces temporal memorization and keeps the approved schema stable. Their omission should not be misrepresented as proof that calendar features are invalid.

### 3.6 Remaining semantic limitations

- ADR 5,400 is retained under the team's data policy because there is no authoritative basis for deleting it, but it strongly influences squared-error diagnostics.
- Zero-ADR and zero-night rows are retained. They are difficult cases and may represent complimentary stays, data conventions, or exceptional bookings; the repository does not invent labels for them.
- `Agent` and `Company` are high-cardinality identifiers. Sparse one-hot encoding is correct and leakage-safe, but rare-category pooling or carefully cross-fitted encodings could be future experiments.
- Unknown one-hot categories are encoded as all zeros. Because the encoder also drops one reference level, an unseen value is algebraically indistinguishable from the reference pattern in that feature block; inference emits a warning through scikit-learn rather than failing.

---

## 4. Preprocessing architecture

### 4.1 Shared-policy design

Regression reuses the team's preprocessing modules. The data flow is:

```text
H2 CSV
  -> load_h2: schema/type/date validation
  -> saved duplicate-group split membership
  -> prepare_task_rows: target and row-policy audit
  -> CategoryReplacementTransformer
  -> FeatureUnion
       |- numerical selector -> Children median imputation
       `- categorical selector -> model-compatible encoder
  -> regression estimator
```

No standalone preprocessing output is fitted on the entire dataset and then supplied to the models. The transform objects are inside each estimator pipeline, so fitting occurs on the training rows or CV fold supplied to `.fit()`.

### 4.2 Missing-value policy

`src/preprocessing/data_policies.py` defines the domain policy:

- `Children`: numeric missing values are not filled globally. The pipeline learns the median from its training input.
- `Country`: missing values become `Unknown`.
- `Agent` and `Company`: missing values become `Not applicable`.
- ADR 5,400, babies 9/10, zero ADR, zero guests, and zero nights are retained and auditable rather than silently removed.

The training-median helper is implemented at `src/preprocessing/numeric.py`, lines 27–31. The numerical pipeline at lines 34–61 applies the learned value only to `Children`. For the OLS preprocessor, numerical scaling is disabled (`make_regression_numeric_pipeline`, lines 64–68), preserving the natural units used in the baseline.

### 4.3 Sparse categorical path

`src/preprocessing/encoding.py`, lines 13–25 constructs:

```python
OneHotEncoder(
    drop="first",
    handle_unknown="ignore",
    sparse_output=True,
)
```

This produces a sparse design matrix suitable for OLS, sparse-scaled Ridge, and Random Forest. `drop="first"` removes one level per feature to avoid exact dummy-variable dependence in the unregularized linear design. `handle_unknown="ignore"` allows valid new category values at inference. The fitted category vocabulary is learned only from training data.

### 4.4 HistGradientBoosting path

HistGradientBoosting does not consume the sparse one-hot design. `src/regression/modeling.py`, lines 131–180 instead composes:

1. the same category-replacement policy;
2. the same numerical feature pipeline;
3. `OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)` for categorical inputs;
4. a dense combined matrix; and
5. a Boolean `categorical_features` mask passed to `HistGradientBoostingRegressor`.

The ordinal codes are not treated as ordered continuous measurements: the mask tells the estimator to use native categorical splits. Each categorical feature must remain below the estimator's `max_bins` cardinality limit. The observed maximum fitted category count is 208, below the default 255-bin limit.

### 4.5 Model-specific transformations

| Model | Numerical path | Categorical path | Output form |
|---|---|---|---|
| OLS | Children median; no scaling | one-hot, drop first | Sparse |
| Ridge | Children median, then `StandardScaler(with_mean=False)` over full sparse design | one-hot, drop first | Sparse |
| Random Forest | Children median; no scaling | one-hot, drop first | Sparse |
| HistGradientBoosting | Children median | ordinal codes plus categorical mask | Dense |
| PCA variants | shared sparse design, `StandardScaler(with_mean=False)`, densification, PCA | one-hot before PCA | Dense after conversion |

Centering a sparse matrix would destroy sparsity, so Ridge and PCA use `with_mean=False`. The PCA path must densify before scikit-learn's configured `PCA(svd_solver="covariance_eigh")`; it is therefore an experiment rather than the default production path.

### 4.6 Alignment invariants

Before metric computation, `src/regression/evaluation.py` checks that observed and predicted arrays are one-dimensional, equal in length, non-empty, and finite. Segment diagnostics convert masks positionally and do not join on potentially duplicated source index labels. Preprocessing tests verify that complete pipelines do not change row order or target alignment.

---

## 5. Data splitting, provenance, and leakage prevention

### 5.1 Duplicate-group split

`src/data/split_data.py`, lines 12–57 computes a group identifier from all 31 original columns, then applies two seeded `GroupShuffleSplit` operations. Exact duplicates therefore stay in one partition. The saved split contains:

| Partition | Rows | Approximate share |
|---|---:|---:|
| Training | 55,299 | 69.71% |
| Validation | 11,966 | 15.08% |
| Final test | 12,065 | 15.21% |
| Total | 79,330 | 100.00% |

Audits report zero duplicate-group overlap between every pair of partitions.

### 5.2 Source provenance

`src/preprocessing/datasets.py`, lines 26–31 records a source signature that is sensitive to both cell changes and row order. Lines 54–67 validate membership. A loader refuses a source file whose signature no longer matches the saved split. This prevents an apparently identical split index from being applied to a reordered or modified CSV.

### 5.3 Loader separation

The ordinary regression experiment loader returns only training and validation data (`src/preprocessing/datasets.py`, lines 111–123). Final-test access is a separate, explicit function at lines 126–132. `train_milestone2.py` contains no final-test loader call, and its result schema contains no test metric field.

### 5.4 Fold-level leakage control

The search procedure derives duplicate-group IDs for the training partition, verifies that each group is assigned wholly to one fold, and passes `groups=` to `GridSearchCV` or `RandomizedSearchCV`. Each pipeline—including imputation, encoding, scaling, and the model—is refitted inside each `GroupKFold` training fold.

The three folds contain:

| Fold | Training rows | Training groups | CV-validation rows | CV-validation groups |
|---|---:|---:|---:|---:|
| 1 | 36,866 | 24,933 | 18,433 | 12,465 |
| 2 | 36,866 | 24,932 | 18,433 | 12,466 |
| 3 | 36,866 | 24,931 | 18,433 | 12,467 |

No duplicate group appears on both sides of a fold.

### 5.5 Final-test governance

`src/regression/finalize_milestone2.py` implements a two-stage guard:

1. `_freeze_selection` checks the validation and PCA records, verifies that no test evidence appears in them, and chooses the frozen candidate without loading test rows.
2. `run_final_evaluation` requires explicit confirmation and refuses to continue if the final-results JSON already exists.

Only then does it load the final test partition, audit group overlap, fit the selected configuration on the combined development set, compute one final result, create diagnostic plots, and save the artifact. The saved record states `final_test_evaluation_count: 1`.

### 5.6 What leakage control does and does not prove

These controls establish separation for the repository's implementation. They do not prove that every H2 field would be available with the same semantics in a new hotel's live booking system. Deployment would require a data-contract review at the exact operational scoring time. Likewise, repeated human inspection of the final plots can influence future design decisions even if code never explicitly tunes on the test metric; this is why the recorded experiment is treated as frozen.

---

## 6. Regression codebase walkthrough

### 6.1 Regression source modules

| File | Primary responsibility |
|---|---|
| `src/regression/constants.py` | Imports the shared target/feature schema and documents excluded/deferred fields |
| `src/regression/modeling.py` | Builds OLS, dummy, Ridge, Random Forest, HistGradientBoosting, and PCA pipelines |
| `src/regression/evaluation.py` | Validates arrays and calculates MAE, MSE, RMSE, and R² |
| `src/regression/diagnostics.py` | Creates prediction, residual, Q–Q, comparison, coefficient, and extreme-error diagnostics |
| `src/regression/tuning.py` | Defines search spaces, group-fold audits, and MAE-refit search objects |
| `src/regression/train_milestone1.py` | Runs OLS/dummy training, validation evaluation, diagnostics, and artifact round trip |
| `src/regression/train_milestone2.py` | Runs baseline/tuned validation comparisons and freezes the validation winner |
| `src/regression/pca_experiments.py` | Compares Ridge and Random Forest with/without 95%-variance PCA |
| `src/regression/finalize_milestone2.py` | Freezes the candidate, performs the single test evaluation, and saves final evidence |
| `src/regression/build_milestone2_artifact.py` | Rebuilds the frozen artifact from development data without reading test data |
| `src/regression/artifact.py` | Saves, loads, validates, and predicts with complete fitted pipelines |
| `src/regression/__init__.py` | Exposes the regression package interface |

### 6.2 Shared dependencies

Regression directly depends on these shared modules rather than copying them:

| File | Regression dependency |
|---|---|
| `src/data/load_data.py` | H2 schema/type/date validation |
| `src/data/split_data.py` | group-aware 70/15/15 split logic |
| `src/preprocessing/data_policies.py` | missing/extreme-value decisions |
| `src/preprocessing/datasets.py` | source signatures and partition loaders |
| `src/preprocessing/features.py` | one authoritative feature/target declaration |
| `src/preprocessing/numeric.py` | training-fitted Children median and numeric selection |
| `src/preprocessing/encoding.py` | regression one-hot encoding |
| `src/preprocessing/pipelines.py` | shared preprocessing composition |
| `src/preprocessing/policies.py` | category replacement and task-row preparation |

### 6.3 Command-line scripts

| Script | Function |
|---|---|
| `scripts/run_milestone1.py` | Run the OLS/dummy baseline workflow |
| `scripts/run_milestone2.py` | Run baseline and tuned validation experiments |
| `scripts/run_regression_pca.py` | Run the PCA comparison |
| `scripts/finalize_milestone2.py` | Perform the guarded final evaluation; requires `--confirm-final-test` |
| `scripts/build_milestone2_artifact.py` | Rebuild the frozen model from training plus validation only |
| `scripts/predict_milestone1.py` | Load the Milestone 1 artifact and predict from JSON |
| `scripts/predict_milestone2.py` | Load the frozen Milestone 2 artifact and predict from JSON; can display recorded results |

### 6.4 Core factory excerpt

`src/regression/modeling.py`, lines 21–44:

```python
def make_ols_pipeline() -> Pipeline:
    return Pipeline([
        ("preprocessor", make_regression_preprocessor()),
        ("model", LinearRegression()),
    ])

def make_ridge_pipeline(**model_params: Any) -> Pipeline:
    return Pipeline([
        ("preprocessor", make_regression_preprocessor()),
        ("scaler", StandardScaler(with_mean=False)),
        ("model", Ridge(solver="lsqr", **model_params)),
    ])
```

The fresh factory call is important: a previously fitted transformer is never reused across experimental candidates. All learned state belongs to that pipeline instance.

### 6.5 Result records

Tracked evidence is separated from generated artifacts:

- `outputs/metrics/milestone1_metrics.json`
- `outputs/regression/milestone2_validation_results.json`
- `outputs/regression/milestone2_model_comparison.csv`
- `outputs/regression/milestone2_pca_results.json`
- `outputs/regression/milestone2_pca_comparison.csv`
- `outputs/regression/milestone2_final_results.json`
- validation, comparison, PCA, and final PNG diagnostics

The fitted `.joblib` files and small inference examples are local under `outputs/artifacts/` and ignored by Git. This keeps the repository/ZIP small while retaining reproducible build commands.

---

## 7. Milestone 1 OLS baseline

### 7.1 Algorithm

Ordinary Least Squares estimates coefficients \(\beta\) by minimizing residual sum of squares:

\[
\hat\beta = \arg\min_\beta \sum_{i=1}^{n}(y_i - x_i^\top\beta)^2.
\]

With an intercept and a design matrix \(X\), the classical full-rank expression is

\[
\hat\beta=(X^\top X)^{-1}X^\top y,
\]

but the implementation uses scikit-learn's numerical solver rather than forming this inverse directly. One-hot `drop="first"` reduces exact category redundancy. OLS is appropriate as the Milestone 1 baseline because it is fast, interpretable, unregularized, and exposes whether an additive relationship already improves meaningfully over constant prediction.

### 7.2 Execution path

`src/regression/train_milestone1.py`, lines 122–341:

1. loads training and validation partitions only;
2. fits a fresh OLS pipeline to training rows;
3. fits mean and median `DummyRegressor` pipelines independently;
4. predicts training and validation rows;
5. computes four metrics for each required comparison;
6. creates predicted-versus-actual, residual-versus-predicted, histogram, and normal Q–Q plots;
7. records fitted category counts, learned `Children` median, and transformed dimensionality;
8. evaluates extreme and operationally unusual segments;
9. saves the complete pipeline and verifies identical predictions after reload; and
10. writes a structured JSON record.

### 7.3 OLS and dummy results

| Model | Split | MAE | MSE | RMSE | R² |
|---|---:|---:|---:|---:|---:|
| OLS | Training | 15.4891 | 1,015.7144 | 31.8703 | 0.5037 |
| OLS | Validation | 15.9404 | 554.6332 | 23.5507 | 0.6463 |
| Mean dummy | Validation | 29.4020 | 1,568.7219 | 39.6071 | -0.0003 |
| Median dummy | Validation | 29.0721 | 1,604.3240 | 40.0540 | -0.0230 |

OLS reduces validation MAE by 45.78% relative to the mean dummy and 45.17% relative to the median dummy. Its positive R² means it explains substantially more validation variance than a constant predictor on this split.

### 7.4 Why training RMSE is worse than validation RMSE

This is not evidence that the validation data were used in fitting. The training split contains an ADR value of 5,400, while the validation distribution is less extreme. Because MSE squares residuals, that observation has disproportionate influence. Training diagnostics report that the top 1% of absolute errors account for 62.04% of training squared error. Removing only the maximum-ADR row from a diagnostic recalculation—not from training—reduces training RMSE from 31.8703 to 22.4985 and raises R² from 0.5037 to 0.6712.

The comparison demonstrates distribution sensitivity. It is not a license to delete the observation after seeing its effect.

### 7.5 Validation failure modes

| Segment | Rows | MAE | RMSE | R² |
|---|---:|---:|---:|---:|
| ADR at/above training 99th percentile | 145 | 53.2746 | 64.3118 | -6.9816 |
| Zero ADR | 158 | 61.4907 | 73.4956 | Not decision-driving |
| Zero total nights | 45 | 86.0052 | 91.7706 | Not decision-driving |

OLS compresses high values toward the center and cannot represent many nonlinear interactions among room type, market segment, channel, lead time, and stay composition. Residual spread increases with predicted ADR, and the Q–Q plot shows heavy tails. These findings justify comparing nonlinear ensembles; they do not make the OLS baseline invalid.

### 7.6 Artifact verification

The local Milestone 1 artifact is a fitted pipeline of 9,639 bytes. Its metadata records the exact feature schema and fitted-state checks. Reloaded predictions match the in-memory predictions, demonstrating that preprocessing state and coefficients are preserved together.

---

## 8. Ridge Regression

### 8.1 Motivation and objective

One-hot encoding creates a wide, correlated design: 20 raw inputs expand to 585 fitted columns in the Milestone 1 pipeline. Ridge Regression stabilizes linear estimates by adding an L2 penalty:

\[
\hat\beta_{\text{ridge}}
= \arg\min_\beta
\left[\sum_{i=1}^{n}(y_i-x_i^\top\beta)^2+\alpha\sum_{j=1}^{p}\beta_j^2\right].
\]

The intercept is not penalized by scikit-learn's estimator. Increasing \(\alpha\) shrinks coefficients toward zero but generally does not make them exactly zero. Ridge can reduce variance in the presence of correlated predictors at the cost of some bias.

### 8.2 Implementation

`src/regression/modeling.py`, lines 38–44 places `StandardScaler(with_mean=False)` between the sparse preprocessor and `Ridge(solver="lsqr")`. Scaling matters because the L2 penalty acts on coefficient magnitude; without comparable feature scales, numerical columns could be penalized differently merely because of their units. `with_mean=False` preserves sparsity.

Baseline configuration:

```text
alpha = 1.0
solver = "lsqr"
```

Search space from `src/regression/tuning.py`, lines 20–23:

```text
alpha in {0.01, 0.1, 1, 10, 100, 1000}
```

All six candidates are evaluated by three-fold `GroupKFold` using negative MAE as the scoring convention and `refit=True` for the best MAE.

### 8.3 Results

| Variant | Alpha | Validation MAE | RMSE | R² |
|---|---:|---:|---:|---:|
| Baseline | 1 | 15.9297 | 23.5858 | 0.6453 |
| Tuned | 100 | **15.9176** | **23.5786** | **0.6455** |

The tuned improvement is only 0.0121 ADR units in MAE. This suggests that coefficient instability was not the primary reason OLS underperformed the tree models. The best CV MAE was 16.2419; search time was 3.262 seconds and validation refit time was 0.173 seconds in the recorded run.

### 8.4 Interpretation

Ridge is academically useful even though it does not win. It tests whether regularization is enough to improve the linear hypothesis class. The near-identical OLS and Ridge results show that the remaining error is more consistent with missing nonlinearities/interactions and difficult target regimes than with uncontrolled linear coefficient variance alone.

---

## 9. Random Forest Regression

### 9.1 Algorithm

A Random Forest fits regression trees to bootstrap samples and averages their predictions:

\[
\hat f_{\text{RF}}(x)=\frac{1}{B}\sum_{b=1}^{B}T_b(x),
\]

where \(B\) is the number of trees. Each tree recursively chooses splits that reduce within-node squared error. Averaging reduces the variance of individual deep trees, while nonlinear splits capture thresholds and interactions that a linear model cannot.

### 9.2 Implementation and an important nuance

`src/regression/modeling.py`, lines 47–72 constructs the sparse-preprocessing pipeline and a `RandomForestRegressor(random_state=42, n_jobs=-1)`. The baseline uses:

```text
n_estimators = 100
max_depth = None
min_samples_leaf = 1
max_features = 1.0
max_samples = None
bootstrap = True  # scikit-learn default
```

`max_features=1.0` means all transformed features are eligible at each split. Thus, the baseline's randomness comes from bootstrap row samples and stochastic tie behavior, not from a random feature subset at every node. The tuned candidates include `max_features="sqrt"` and `0.5`, so those candidates also investigate feature subsampling. This nuance matters when relating the implementation to Breiman's original Random Forest formulation.

### 9.3 Search space

`src/regression/tuning.py`, lines 24–31 defines:

```text
n_estimators       in {100, 160, 240}
max_depth          in {None, 12, 20, 30}
min_samples_leaf   in {1, 2, 4, 8}
max_features       in {"sqrt", 0.5, 1.0}
max_samples        in {None, 0.8}
```

The Cartesian space is deliberately not exhausted. Eight seeded `RandomizedSearchCV` candidates are compared with three group folds. This bounds runtime while examining depth, leaf regularization, feature subsampling, row subsampling, and forest size.

### 9.4 Results

| Variant | Key parameters | Validation MAE | RMSE | R² |
|---|---|---:|---:|---:|
| Baseline | 100 trees; depth unlimited; leaf 1; all features; all bootstrap rows | **11.4274** | **19.8333** | **0.7492** |
| Tuned | 100 trees; depth unlimited; leaf 4; 50% features; 80% rows | 12.2110 | 20.4246 | 0.7340 |

The constrained tuned model generalized worse than the baseline on the held-out validation partition even though it was the best of the eight sampled CV candidates. Its best CV MAE was 12.8020. Search time was 590.334 seconds and validation refit time was 77.532 seconds, compared with 25.551 seconds for the recorded baseline fit.

### 9.5 Why the untuned model can win

Hyperparameter tuning is a comparison process, not a guarantee of improvement. Plausible reasons include:

- only eight combinations were sampled from a large space;
- the selected CV average and the fixed validation partition estimate performance with different subsets;
- `min_samples_leaf=4`, 80% row subsampling, and 50% feature sampling add regularization that may be excessive for this representation; and
- the baseline's fully grown trees may capture rare but repeatable H2 price interactions.

The implementation reports the result rather than replacing the validation rule after seeing it. The baseline remains the selected model because it has the lowest held-out validation MAE of every recorded candidate.

### 9.6 Computational considerations

The sparse one-hot matrix avoids a dense 55,299-by-585 intermediate representation. Forest memory is nevertheless substantial because 100 deep trees are stored; the final artifact is approximately 69.2 MB. `n_jobs=-1` parallelizes tree fitting, while the fixed random seed preserves deterministic construction for the pinned dependency version.

---

## 10. Histogram Gradient Boosting

### 10.1 Algorithm

Gradient boosting constructs an additive predictor in stages:

\[
F_m(x)=F_{m-1}(x)+\eta h_m(x),
\]

where each tree \(h_m\) is fitted to reduce the current loss and \(\eta\) is the learning rate. For squared error, the negative gradient corresponds to residual-like errors. Histogram-based boosting first bins continuous values, then evaluates split candidates over bins rather than every unique value, reducing computation on larger datasets.

The repository uses scikit-learn's `HistGradientBoostingRegressor`; it is not LightGBM and does not implement LightGBM's GOSS/EFB algorithms. The LightGBM paper is relevant background for efficient histogram-based boosting, not evidence that the implementations are identical.

### 10.2 Separate compatible preprocessing

Sparse one-hot output is not passed to HistGradientBoosting. The implementation creates a dense feature array with ten numerical columns followed by ten ordinal-coded categorical columns. A Boolean mask marks exactly the categorical positions. As documented by scikit-learn, native categorical handling considers partitions of category sets instead of treating codes as a numerical order.

Unknown inference categories receive code `-1`, which the estimator handles as missing/unknown categorical input. The training category cardinalities are audited against `max_bins`.

### 10.3 Baseline and search settings

Baseline:

```text
learning_rate = 0.1
max_iter = 100
max_leaf_nodes = 31
min_samples_leaf = 20
l2_regularization = 0.0
random_state = 42
```

Randomized search space (`src/regression/tuning.py`, lines 32–38):

```text
learning_rate       in {0.03, 0.05, 0.1}
max_iter            in {100, 200, 300}
max_leaf_nodes      in {15, 31, 63}
min_samples_leaf    in {10, 20, 40}
l2_regularization   in {0.0, 0.1, 1.0, 10.0}
```

Eight seeded candidates are evaluated with the same three group folds and MAE refit rule.

### 10.4 Results

| Variant | Key parameters | Validation MAE | RMSE | R² |
|---|---|---:|---:|---:|
| Baseline | lr .10; 100 iters; 31 leaves; min leaf 20; L2 0 | 12.4455 | 20.2427 | 0.7387 |
| Tuned | lr .05; 100 iters; 63 leaves; min leaf 20; L2 1 | **12.3686** | **19.9117** | **0.7472** |

The tuned model improves MAE by 0.0769 and RMSE by 0.3310 over the baseline. Its best CV MAE is 12.7449. Search time was 19.875 seconds and refit time 0.767 seconds, illustrating the computational advantage of histogram boosting in this experiment. Its R² is close to the Random Forest baseline, but its MAE is 0.9412 ADR units higher, so the predeclared selection rule does not choose it.

### 10.5 Limitations

Native categorical support avoids the depth inefficiency of one-hot splits, but high-cardinality identifiers can still make category partitions difficult to estimate. Boosting settings were searched over a deliberately small academic budget. The result supports this configuration on the frozen split; it does not establish that all gradient-boosting libraries or larger searches would rank below Random Forest.

---

## 11. Hyperparameter search and model selection

### 11.1 Search protocol

`src/regression/tuning.py`, lines 15–18 fixes:

```text
random seed = 42
CV folds = 3
scoring = negative mean absolute error
```

Scikit-learn exposes loss metrics as scores to maximize, hence the negative sign. Reported CV MAE is converted back to a positive error. Ridge uses deterministic grid search over six candidates. Random Forest and HistGradientBoosting use seeded randomized search over eight candidates each.

### 11.2 Why MAE is the primary criterion

MAE is in ADR units and does not square large residuals. The H2 target contains an extreme 5,400 value and difficult zero-ADR regimes, so MAE provides a stable central error criterion. RMSE remains required and is reported because it emphasizes large misses; R² describes proportional variance reduction against the mean target baseline. No single metric is treated as a complete performance description.

### 11.3 Selection rule

`src/regression/train_milestone2.py`, lines 95–110 sorts candidates by:

1. lowest validation MAE;
2. if tied, lowest validation RMSE; and
3. if still tied, highest validation R².

This rule is implemented in code and tested. It selects `random_forest_baseline`. The validation record is written before final-test access and includes the selected model label, parameter values, candidate evidence, CV settings, split hashes, and a declaration that test data were not read.

### 11.4 Search-space adequacy

The searches meet the project requirement to tune each Milestone 2 model, but they are not exhaustive optimization. The Random Forest result in particular shows why search coverage must be described honestly: the sampled tuned candidate is worse than the factory baseline. A future experiment could use a larger nested or repeated group-aware design, but doing so after observing final-test behavior would constitute a new study rather than a correction to this one.

### 11.5 Timing summary

| Model | Baseline fit | Search | Selected tuned refit |
|---|---:|---:|---:|
| Ridge | 0.185 s | 3.262 s | 0.173 s |
| Random Forest | 25.551 s | 590.334 s | 77.532 s |
| HistGradientBoosting | 0.600 s | 19.875 s | 0.767 s |

Times are recorded observations from one environment, not hardware-independent benchmarks.

---

## 12. PCA experiments

### 12.1 Requirement and hypothesis

The course rubric requires PCA on a prepared numerical representation, a justified component choice, and supervised comparisons with and without PCA. The hypothesis was that a lower-dimensional orthogonal representation might reduce redundancy in the 585-column sparse one-hot design.

### 12.2 Pipeline

`src/regression/modeling.py`, lines 98–128 builds:

```text
shared preprocessor
  -> StandardScaler(with_mean=False)
  -> sparse-to-dense conversion
  -> PCA(n_components=0.95, svd_solver="covariance_eigh")
  -> Ridge or Random Forest
```

The 95% threshold chooses the smallest component count whose cumulative explained variance reaches at least 0.95. PCA is fitted only on training rows inside the pipeline. The validation rows are transformed using those fitted loadings.

### 12.3 Dimensionality and explained variance

| Raw approved features | Prepared features | PCA components | Retained variance |
|---:|---:|---:|---:|
| 20 | 585 | 525 | 95.0162% |

The modest reduction—only 60 dimensions—reflects the many categorical indicator directions that carry nontrivial variance.

### 12.4 Supervised comparison

| Model | Representation | Validation MAE | MSE | RMSE | R² |
|---|---|---:|---:|---:|---:|
| Ridge | Original | **15.9297** | **556.2910** | **23.5858** | **0.6453** |
| Ridge | PCA | 19.6391 | 753.2834 | 27.4460 | 0.5196 |
| Random Forest | Original | **11.4274** | **393.3591** | **19.8333** | **0.7492** |
| Random Forest | PCA | 13.4998 | 468.5980 | 21.6471 | 0.7012 |

PCA degrades both models. The finding is unsurprising in retrospect: PCA preserves unsupervised input variance, not target relevance. It also mixes sparse categorical indicators into dense linear combinations that are less natural for axis-aligned tree splits. The experiment meets the rubric and supplies negative evidence; it does not justify inserting PCA into the final pipeline.

### 12.5 Resource limitation

Densification increases memory cost and is a scaling concern. The H2 experiment completed, but the PCA path is unsuitable as a default inference representation without a separate resource analysis. `TruncatedSVD` could preserve sparsity in a future study, but it is not interchangeable with the rubric's completed PCA evidence and was not added after finalization.

---

## 13. Metrics and diagnostic methods

### 13.1 Metric definitions

For residuals \(e_i=y_i-\hat y_i\) over \(n\) observations:

\[
\operatorname{MAE}=\frac{1}{n}\sum_{i=1}^{n}|e_i|,
\]

\[
\operatorname{MSE}=\frac{1}{n}\sum_{i=1}^{n}e_i^2,
\]

\[
\operatorname{RMSE}=\sqrt{\operatorname{MSE}},
\]

\[
R^2=1-\frac{\sum_i(y_i-\hat y_i)^2}{\sum_i(y_i-\bar y)^2}.
\]

MAE and RMSE use ADR units, while MSE uses squared ADR units. R² is dimensionless and can be negative when a model is worse than the mean predictor. `src/regression/evaluation.py`, lines 12–26 computes these using scikit-learn after strict alignment and finiteness checks.

### 13.2 Dummy regressors

The mean dummy predicts the training target mean for every row; the median dummy predicts the training target median. They verify that the OLS baseline extracts useful feature signal. A near-zero R² for the mean dummy is expected. The median dummy can have negative R² because R² is based on squared error around the mean, not median absolute error.

### 13.3 Predicted-versus-actual plot

`src/regression/diagnostics.py`, lines 28–41 draws actual ADR on one axis, predictions on the other, and a 45-degree reference line. Departures from the line reveal systematic bias, range compression, unusual target regimes, and heteroscedasticity.

### 13.4 Residual-versus-predicted plot

Lines 44–55 plot \(e_i=y_i-\hat y_i\) against \(\hat y_i\). An idealized pattern is centered around zero without a funnel or curve. The OLS plot shows widening variance and nonlinear structure. The final forest plot is better centered but still has greater spread in unusual price regimes.

### 13.5 Distribution and normal Q–Q plot

Lines 58–74 combine a residual histogram with a normal Q–Q plot. Neither OLS fitting nor the tree models require residual normality for prediction, but the Q–Q view makes heavy tails visible and cautions against informal normal-error interpretations.

### 13.6 Extreme and segment diagnostics

Lines 113–132 compare metrics for the full set, selected unusual segments, and diagnostic versions excluding the maximum ADR observation. These are interpretive calculations only. They do not refit models, alter the reported primary metric, or remove rows from the official evaluation.

### 13.7 Why multiple views are necessary

Aggregate metrics can hide materially different residual structures. Anscombe's classic demonstration motivates visual inspection; Willmott and Matsuura motivate careful distinction between MAE as average absolute error and RMSE as a statistic that increases with the spread and magnitude of large errors. The implementation therefore uses MAE for selection, RMSE for tail sensitivity, R² for relative variance explanation, and plots for structure.

---

## 14. Complete validation results and interpretation

### 14.1 Validation comparison

| Model | Variant | Validation MAE | Validation MSE | Validation RMSE | Validation R² |
|---|---|---:|---:|---:|---:|
| Mean dummy | Baseline | 29.4020 | 1,568.7219 | 39.6071 | -0.0003 |
| Median dummy | Baseline | 29.0721 | 1,604.3240 | 40.0540 | -0.0230 |
| OLS | Baseline | 15.9404 | 554.6332 | 23.5507 | 0.6463 |
| Ridge | Baseline | 15.9297 | 556.2910 | 23.5858 | 0.6453 |
| Ridge | Tuned, α=100 | 15.9176 | 555.9494 | 23.5786 | 0.6455 |
| Random Forest | Baseline | **11.4274** | **393.3591** | **19.8333** | **0.7492** |
| Random Forest | Tuned | 12.2110 | 417.1650 | 20.4246 | 0.7340 |
| HistGradientBoosting | Baseline | 12.4455 | 409.7681 | 20.2427 | 0.7387 |
| HistGradientBoosting | Tuned | 12.3686 | 396.4768 | 19.9117 | 0.7472 |

### 14.2 Principal findings

1. **All learned models beat the dummy baselines.** The features contain meaningful ADR signal.
2. **Linear regularization has limited effect.** OLS and both Ridge variants cluster near MAE 15.9.
3. **Nonlinear tree models improve materially.** The Random Forest baseline reduces MAE by 4.5130 relative to OLS, or 28.31%.
4. **The tuned candidate is not automatically the winner.** The tuned forest loses to its own baseline; reporting both is required for a fair comparison.
5. **HistGradientBoosting is competitive and efficient.** Its tuned R² is only 0.0020 below the winning forest's R² and its search is much faster, but its MAE is higher.
6. **PCA is harmful here.** Both supervised PCA comparisons are worse than their original representations.

### 14.3 Interpretation of model capacity

The results support the existence of nonlinear thresholds and feature interactions in ADR. Market segment, room type, channel, country, agent/company identifiers, booking horizon, party composition, and stay length can combine in ways that a single additive coefficient per prepared feature cannot capture. Trees partition these regions directly.

This is an empirical explanation, not a causal claim. Feature importance or predictive splits would not prove that changing a feature causes ADR to change. Several variables are administrative categories or customer-history proxies.

### 14.4 Why the validation winner is defensible

The winner was chosen by a rule written in source, applied to a held-out validation partition, and frozen before the final test load. It has the lowest validation MAE and RMSE and the highest validation R² among all non-PCA candidates. No numerical target was artificially imposed, and no row deletion or feature addition was performed to make the value cross a threshold.

---

## 15. Frozen final evaluation and generalization

### 15.1 Finalization sequence

The validation winner was frozen as `random_forest_baseline` with the baseline parameter set. `src/regression/finalize_milestone2.py`, lines 105–230 then:

1. verifies explicit final-test confirmation;
2. refuses to overwrite an existing final result;
3. validates the selection and PCA evidence hashes;
4. loads the protected test partition for the first and only recorded evaluation;
5. verifies zero duplicate-group overlap with development rows;
6. concatenates training and validation into 67,265 development rows;
7. fits a fresh selected pipeline on development data;
8. predicts 12,065 final-test rows;
9. computes the four required metrics and diagnostic summaries;
10. saves the fitted artifact, reloads it, and checks prediction equivalence; and
11. writes the final JSON and plots.

### 15.2 Development and final-test metrics

| Evaluation set | Rows | MAE | MSE | RMSE | R² |
|---|---:|---:|---:|---:|---:|
| Combined development (train + validation) | 67,265 | 3.2864 | 92.0759 | 9.5956 | 0.9531 |
| Protected final test | 12,065 | **11.8631** | **400.8908** | **20.0223** | **0.7438** |

The development score is not an estimate of generalization because the deep forest is evaluated on data used to fit its trees. The final-test score is the relevant held-out estimate. Its MAE is 0.4357 higher than the original validation MAE, RMSE is 0.1890 higher, and R² is 0.0054 lower. These differences are small enough to support stable generalization across the two held-out partitions, while the development/test gap confirms substantial training fit and some overfitting.

### 15.3 Final-test error structure

The final residual mean is 1.1386 ADR units, and the median residual is 0. The 99th percentile of absolute error is 74.57, while the maximum absolute error is 240.68. The top 1% of absolute errors account for 29.94% of test squared error.

Representative large misses from the saved diagnostic record include:

| Actual ADR | Predicted ADR | Residual (`actual - predicted`) | Interpretation |
|---:|---:|---:|---|
| 0.00 | 240.68 | -240.68 | Exceptional zero-ADR record in a high-price feature region |
| 365.00 | 169.93 | 195.07 | Underprediction at the upper observed test range |
| 44.00 | 221.84 | -177.84 | Strong overprediction for an unusual combination |
| 300.00 | 127.45 | 172.55 | High-ADR underprediction |

There are 175 zero-ADR records in the final test set. Excluding only the maximum-ADR test record in a diagnostic recalculation yields MAE 11.8480, RMSE 19.9442, and R² 0.7449; the official metrics remain the full-set values above.

### 15.4 Generalization claim boundary

The single protected result supports this statement:

> With the frozen H2 duplicate-group split and approved 20-feature pre-arrival schema, the selected 100-tree Random Forest achieved final-test MAE 11.8631, RMSE 20.0223, and R² 0.7438.

It does **not** support claims that the model has 74.38% accuracy, predicts every hotel equally well, is optimal among all algorithms, or will retain the same error after temporal, geographic, or operational distribution shift.

### 15.5 Why the test must remain closed

The test metric has now been reported. Trying new parameters and preferring those that improve this same partition would turn the test set into a validation set and bias the estimate. Future model development should version a new protocol, retain the current evidence unchanged, and reserve a new untouched evaluation source when possible.

---

## 16. Saved artifacts and inference

### 16.1 Artifact contents

`src/regression/artifact.py`, lines 44–66 serializes a dictionary containing:

- artifact format/version metadata;
- model label and Milestone designation;
- exact target and ordered feature schema;
- the complete fitted scikit-learn pipeline;
- dependency/runtime metadata; and
- fitted-state/schema checks.

The final local artifact is `outputs/artifacts/milestone2_final_pipeline.joblib`, approximately 69.2 MB, with recorded SHA-256:

```text
bffc6f82635ac736d393bd39da349a1b3b37825601fef271af59b3eafdd3776b
```

It is intentionally ignored by Git and should be built locally for the submission runtime.

### 16.2 Loading validation

`load_regression_artifact`, lines 79–98 validates the payload format, feature schema, pipeline type, and fitted state. A malformed or incompatible file fails before prediction rather than silently returning values from a partially understood object.

### 16.3 Inference schema

`validate_inference_frame`, lines 28–41 requires exactly the 20 approved feature names. It:

- rejects missing columns;
- rejects unrecognized extra columns;
- reorders valid columns into training order; and
- does not require `ADR`, so target-free inference is supported.

The complete pipeline then applies category replacements, the learned `Children` median, fitted encoders, and the estimator. Prediction does not refit any object.

### 16.4 Command-line inference

After installing the pinned dependencies and building or restoring the artifact, the Milestone 2 prediction flow is:

```powershell
python scripts/predict_milestone2.py --input-json outputs/artifacts/milestone2_inference_example.json
```

The JSON may be one record or a collection in the shape accepted by the script, but every record must supply the approved fields. `--show-results` displays the frozen result summary; it does not recompute final-test metrics.

To reconstruct the selected artifact from training plus validation without reading the final test partition:

```powershell
python scripts/build_milestone2_artifact.py
```

`src/regression/build_milestone2_artifact.py`, lines 39–48 first verifies that reconstruction of the saved validation/PCA selection agrees with the recorded final choice. Lines 51–107 then fit on development data only and label the build record `final_test_data_read: false`.

### 16.5 Round-trip evidence

The finalizer saves, reloads, and compares predictions with zero observed maximum difference. A separate generic artifact test performs the same concept on a small fixture. The saved inference example produces approximately 77.148 ADR units under the recorded artifact.

### 16.6 Compatibility limits

Joblib/scikit-learn artifacts are not a stable cross-version interchange standard. Rebuilding with the pinned environment is preferred when dependency versions change. Exact byte identity is not guaranteed across Python/library/platform versions even when predictions remain numerically equivalent. The source schema, frozen parameters, result records, and tests are therefore as important as the binary artifact.

---

## 17. Automated verification and test coverage

### 17.1 Suite organization

The repository reports 41 automated tests across four files:

| Test file | Count | Regression-relevant scope |
|---|---:|---|
| `tests/test_preprocessing.py` | 14 | shared policies, source/split integrity, unfitted loaders, regression row retention, pipeline alignment, prediction-time learned statistics |
| `tests/test_regression_unit.py` | 12 | metrics, feature leakage, schema, model factory compatibility, group folds, MAE search |
| `tests/test_regression_integration.py` | 6 | hashes/partitions, fitted artifact, metric recalculation, reload equality, no test evidence, required outputs |
| `tests/test_regression_milestone2.py` | 9 | explicit test loader, parameter reconstruction, selection, PCA, frozen evidence, artifact round trip, final summary |
| **Total** | **41** | |

Some shared preprocessing tests also protect other project tasks. Their presence in the same file does not mean this regression documentation evaluates those other models.

### 17.2 Preprocessing and provenance tests

The regression-relevant checks in `tests/test_preprocessing.py` establish that:

- category replacement preserves the input frame and identifier values;
- regression requires a target for training but retains zero-ADR and zero-night records;
- invalid or ambiguous row IDs fail clearly;
- ordinary loaders return unfitted objects and no final-test outputs;
- saved membership rejects ambiguous or crossed duplicate groups;
- source signatures detect changed cells and row order;
- a loader refuses mismatched source data;
- complete pipelines preserve row count, row order, and target alignment; and
- prediction needs no target and uses fitted training statistics.

### 17.3 Unit tests

`tests/test_regression_unit.py` contains:

| Test | What it proves |
|---|---|
| `test_metrics_match_hand_calculation` | Metric formulas match a small known example |
| `test_metrics_reject_invalid_alignment_and_nonfinite_values` | Misaligned/NaN/inf arrays cannot produce silent metrics |
| `test_segment_metrics_use_row_order_not_source_index_labels` | Duplicate dataframe indices do not misalign segment diagnostics |
| `test_approved_prediction_point_and_target` | Prediction point and ADR target constants are frozen |
| `test_target_and_later_outcomes_are_not_features` | Target and documented leakage fields are absent |
| `test_inference_schema_reorders_and_rejects_missing_or_extra` | Inference contract is exact and deterministic |
| `test_ols_uses_fresh_unfitted_sparse_preprocessing` | Baseline factory returns an unfitted independent sparse pipeline |
| `test_ridge_and_random_forest_accept_team_sparse_output` | Both families fit the shared representation |
| `test_hist_gradient_boosting_uses_separate_dense_categorical_path` | HGB does not receive incompatible sparse one-hot output |
| `test_milestone2_factories_apply_requested_parameters` | Factory arguments reach the estimator correctly |
| `test_group_folds_keep_duplicate_groups_together` | CV never separates an exact-duplicate group |
| `test_searches_use_group_cv_and_mae_refit` | Search objects use the required CV and objective |

These tests cover invariants rather than merely confirming that a script exits successfully.

### 17.4 Integration tests

`tests/test_regression_integration.py` verifies the saved Milestone 1 evidence end to end:

- source and partition hashes satisfy the recorded contract;
- the artifact contains a fitted complete pipeline;
- saved/recomputed predictions align with metric calculations;
- loaded-artifact predictions match the saved behavior;
- the Milestone 1 record contains no final-test evaluation and all metrics are finite; and
- required JSON and PNG outputs exist and are non-empty.

### 17.5 Milestone 2 tests

`tests/test_regression_milestone2.py` verifies:

- the final-test loader is explicit and its duplicate groups are disjoint;
- saved search parameters omit internal pipeline prefixes, so they can rebuild public model factories;
- selection obeys MAE, then RMSE, then R²;
- every recorded parameter dictionary rebuilds its model family;
- PCA is training-fitted, reaches the threshold, and reduces dimension;
- frozen selection evidence contains no test metrics;
- generic save/load preserves predictions;
- the result summary exposes selection, tuning, and final metrics; and
- the artifact builder uses the frozen selection without reading the final test set.

### 17.6 Coverage limitations

Passing tests does not establish statistical optimality. The suite does not prove live-hotel schema equivalence, future temporal performance, fairness across protected groups, or resilience to arbitrary dependency upgrades. Plot interpretation and the substantive meaning of the prediction point still require human review. The explicit final-loader test reads the protected partition to verify disjointness; once the final experiment was completed, routine documentation verification excluded that one test to avoid unnecessary repeated access.

### 17.7 Current verification policy

For a safe post-finalization audit, 40 of the 41 tests can be rerun while excluding only:

```text
tests.test_regression_milestone2.Milestone2RegressionTests.
test_final_test_loader_is_explicit_and_group_disjoint
```

That exclusion is governance, not a hidden failure. The test passed in the reported full suite, and the saved final record already documents zero overlap. Reopening the partition for a documentation-only change would add no model evidence.

---

## 18. Academic and official-documentation foundations

### 18.1 Research-to-implementation traceability

| Source | Relevant idea | Concrete implementation connection | Boundary of the connection |
|---|---|---|---|
| António, de Almeida, & Nunes (2019) | H1/H2 dataset construction, variables, ADR semantics, pre-arrival record updates | H2 schema validation, target interpretation, prediction point | The paper supplies data semantics, not this model's accuracy |
| Hoerl & Kennard (1970) | L2-penalized least squares | Ridge candidate and alpha search | Modern solver and sparse pipeline are scikit-learn implementations |
| Breiman (2001) | Averaging randomized regression trees | Random Forest comparison | Baseline uses all features per split; bootstrap still supplies randomness |
| Friedman (2001) | Stage-wise gradient boosting | HistGradientBoosting rationale | scikit-learn's histogram/categorical details are implementation-specific |
| Ke et al. (2017) | Efficient histogram-based GBDT context | Motivation for binned boosting efficiency | Repository uses scikit-learn HGB, not LightGBM's GOSS/EFB |
| Bergstra & Bengio (2012) | Random search can efficiently explore influential hyperparameters | Eight-candidate RF/HGB randomized searches | Small search budget does not guarantee the global optimum |
| Cawley & Talbot (2010) | Selection overfitting and biased evaluation | Separate validation/CV selection and final test | A single split still has sampling uncertainty |
| Roberts et al. (2017) | Cross-validation must reflect dependence structure | Duplicate-group-aware folds | Exact duplicates are addressed; all possible temporal/spatial dependence is not |
| Kaufman et al. (2012) | Leakage can enter through variables and preprocessing | feature exclusions, pipeline fit boundaries, explicit test access | Deployment-time feature availability still needs operational verification |
| Jolliffe & Cadima (2016) | PCA, explained variance, and interpretation | 95%-variance PCA comparison | PCA is unsupervised and need not improve prediction |
| Anscombe (1973) | Similar summaries can hide different structures | required residual and prediction plots | Diagnostics reveal patterns but do not by themselves repair them |
| Willmott & Matsuura (2005) | MAE and RMSE convey different error properties | MAE selection plus RMSE reporting | Their application domain differs; metric definitions remain relevant |
| Micci-Barreca (2001) | High-cardinality categorical predictors require deliberate treatment | documents future alternatives for Agent/Company | Target encoding was not implemented because naïve use could leak |

### 18.2 Official scikit-learn documentation used

The code behavior is tied to the pinned scikit-learn version and the following official interfaces:

- `LinearRegression`: https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LinearRegression.html
- `Ridge`: https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.Ridge.html
- `RandomForestRegressor`: https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestRegressor.html
- `HistGradientBoostingRegressor`: https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.HistGradientBoostingRegressor.html
- Native categorical boosting: https://scikit-learn.org/stable/modules/ensemble.html#categorical-features-support
- `OneHotEncoder`: https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.OneHotEncoder.html
- `StandardScaler`: https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.StandardScaler.html
- `PCA`: https://scikit-learn.org/stable/modules/generated/sklearn.decomposition.PCA.html
- `Pipeline`: https://scikit-learn.org/stable/modules/generated/sklearn.pipeline.Pipeline.html
- `GroupKFold`: https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.GroupKFold.html
- Regression metrics: https://scikit-learn.org/stable/modules/model_evaluation.html#regression-metrics

### 18.3 References

1. António, N., de Almeida, A., & Nunes, L. (2019). Hotel booking demand datasets. *Data in Brief, 22*, 41–49. https://doi.org/10.1016/j.dib.2018.11.126
2. Anscombe, F. J. (1973). Graphs in statistical analysis. *The American Statistician, 27*(1), 17–21. https://doi.org/10.1080/00031305.1973.10478966
3. Bergstra, J., & Bengio, Y. (2012). Random search for hyper-parameter optimization. *Journal of Machine Learning Research, 13*, 281–305. https://www.jmlr.org/papers/v13/bergstra12a.html
4. Breiman, L. (2001). Random forests. *Machine Learning, 45*, 5–32. https://doi.org/10.1023/A:1010933404324
5. Cawley, G. C., & Talbot, N. L. C. (2010). On over-fitting in model selection and subsequent selection bias in performance evaluation. *Journal of Machine Learning Research, 11*, 2079–2107. https://www.jmlr.org/papers/v11/cawley10a.html
6. Friedman, J. H. (2001). Greedy function approximation: A gradient boosting machine. *The Annals of Statistics, 29*(5), 1189–1232. https://doi.org/10.1214/aos/1013203451
7. Hoerl, A. E., & Kennard, R. W. (1970). Ridge regression: Biased estimation for nonorthogonal problems. *Technometrics, 12*(1), 55–67. https://doi.org/10.1080/00401706.1970.10488634
8. Jolliffe, I. T., & Cadima, J. (2016). Principal component analysis: A review and recent developments. *Philosophical Transactions of the Royal Society A, 374*, 20150202. https://doi.org/10.1098/rsta.2015.0202
9. Kaufman, S., Rosset, S., Perlich, C., & Stitelman, O. (2012). Leakage in data mining. *ACM Transactions on Knowledge Discovery from Data, 6*(4), Article 15. https://doi.org/10.1145/2382577.2382579
10. Ke, G., Meng, Q., Finley, T., Wang, T., Chen, W., Ma, W., Ye, Q., & Liu, T.-Y. (2017). LightGBM: A highly efficient gradient boosting decision tree. *Advances in Neural Information Processing Systems, 30*. https://papers.neurips.cc/paper/2017/hash/6449f44a102fde848669bdd9eb6b76fa-Abstract.html
11. Micci-Barreca, D. (2001). A preprocessing scheme for high-cardinality categorical attributes in classification and prediction problems. *ACM SIGKDD Explorations Newsletter, 3*(1), 27–32. https://doi.org/10.1145/507533.507538
12. Roberts, D. R., Bahn, V., Ciuti, S., et al. (2017). Cross-validation strategies for data with temporal, spatial, hierarchical, or phylogenetic structure. *Ecography, 40*(8), 913–929. https://doi.org/10.1111/ecog.02881
13. Willmott, C. J., & Matsuura, K. (2005). Advantages of the mean absolute error (MAE) over the root mean square error (RMSE) in assessing average model performance. *Climate Research, 30*, 79–82. https://doi.org/10.3354/cr030079

---

## 19. Final rubric traceability matrix

| Regression deliverable | Source implementation | Saved evidence | Automated check | Result |
|---|---|---|---|---|
| H2-only data and schema | `src/data/load_data.py` | split/provenance fields in JSON | source signature and partition tests | Passed |
| Explicit ADR prediction point | `src/preprocessing/features.py` | docs/feature decisions | unit constant test | Passed |
| Leakage-safe 20-feature schema | `features.py`, `constants.py` | preprocessing audit in M1 JSON | excluded-field/schema tests | Passed |
| Train/validation/test separation | `split_data.py`, `datasets.py` | 55,299 / 11,966 / 12,065 counts | hash/group tests | Passed |
| Training-fitted preprocessing | pipeline factories | fitted medians/categories in JSON/artifact | unfitted/fitted/prediction tests | Passed |
| OLS baseline | `modeling.py`, `train_milestone1.py` | validation MAE 15.9404 | factory and integration tests | Passed |
| Dummy comparisons | `make_dummy_pipeline` | mean and median metrics | finite/recalculation checks | Passed |
| Three Milestone 2 families | `modeling.py` | Ridge, RF, HGB records | factory compatibility tests | Passed |
| Baseline and tuned variants | `train_milestone2.py`, `tuning.py` | six M2 comparison rows | parameter rebuild/search tests | Passed |
| Ensemble/boosting model | RF and HGB factories | validation comparison | compatibility tests | Passed |
| Group-aware CV | `tuning.py` | three fold audits | group-fold/search tests | Passed |
| MAE/MSE/RMSE/R² | `evaluation.py` | all result JSON/CSV files | hand-calculation test | Passed |
| PCA and explained variance | `pca_experiments.py` | 525 components, 95.0162% | PCA training/dimension test | Passed |
| With/without PCA comparisons | Ridge/RF PCA pipelines | PCA comparison JSON/CSV/PNG | result consistency | Passed |
| Validation-based selection | `_select_best_model` | frozen RF baseline label | tie-rule test | Passed |
| Single final evaluation | `finalize_milestone2.py` | final JSON count = 1 | frozen-summary checks | Passed |
| Diagnostic plots | `diagnostics.py` | validation/final PNG files | required-output checks | Passed |
| Saved complete pipeline | `artifact.py` | local ignored joblib | fitted/round-trip tests | Passed |
| Target-free CLI inference | prediction scripts | local example JSON | schema and round-trip tests | Passed |
| Reproducible artifact rebuild | `build_milestone2_artifact.py` | build metadata | no-final-test builder test | Passed |
| Academic rationale | this document and feature decisions | bibliography/traceability | human review | Completed |

### 19.1 Milestone status

- **Milestone 1:** complete—OLS, dummy comparisons, validation metrics, diagnostics, artifact, inference, and report evidence.
- **Milestone 2:** complete—three additional model families, baseline/tuned comparisons, group CV, PCA experiment, frozen selection, one final test evaluation, and final artifact workflow.
- **Not claimed:** perfect prediction, exhaustive optimization, causal interpretation, external-hotel validation, or a second independent final-test estimate.

---

## 20. Teaching-assistant questions and defensible answers

### Q1. What exactly is the model predicting?

It predicts the `ADR` value recorded for an H2 booking at the dataset's pre-arrival snapshot. ADR is derived from lodging transactions divided by staying nights. Because canceled bookings are present, the value is not guaranteed realized revenue.

### Q2. Why is the prediction point not called “booking creation”?

The source publication describes variables updated from change logs up to the day before arrival when available. “Booking creation” would incorrectly imply that no later recorded booking-state information is present. The implementation therefore uses the more accurate phrase “recorded pre-arrival booking snapshot.”

### Q3. Why keep canceled bookings?

The regression target exists for them, the official task specifies H2 ADR regression, and the publication includes canceled and non-canceled records. Removing them would redefine the study population without an authorized rule.

### Q4. Which fields were removed for leakage?

`IsCanceled`, `ReservationStatus`, `ReservationStatusDate`, `AssignedRoomType`, `BookingChanges`, `DepositType`, and `DaysInWaitingList`. The first three directly reveal outcomes/status; the others may incorporate later operational or elapsed-time information at the chosen snapshot.

### Q5. Why omit year, week number, and day of month?

They are documented as safe-but-deferred rather than leaks. The conservative schema avoids high-resolution calendar memorization and temporal fragility. A future time-aware experiment could evaluate them under a new frozen protocol.

### Q6. Was preprocessing fitted before the split?

No. The split membership is created from raw rows. Learned imputation, encoding, scaling, and PCA are inside model pipelines fitted only on training data, CV training folds, or the combined development set after final selection.

### Q7. How are exact duplicates handled?

All 31 raw columns define a duplicate-group ID. Group-aware splitting and CV keep every exact-duplicate group on one side of each boundary. Recorded overlap is zero.

### Q8. Why use OLS first?

It is an interpretable, fast, academically standard baseline. It tests whether additive effects after defensible preprocessing beat constant prediction before introducing complex ensembles.

### Q9. Why does OLS drop one category level?

With an intercept, all one-hot levels for a categorical variable are linearly dependent. Dropping one reference level avoids exact dummy-variable dependence and makes coefficients relative to that reference.

### Q10. Why is OLS training RMSE worse than validation RMSE?

The training split contains the ADR 5,400 extreme. Squared error gives it disproportionate influence. MAE remains slightly better on training, and a diagnostic excluding only that maximum—not an official metric—shows the expected RMSE pattern.

### Q11. Why report both MAE and RMSE?

MAE is an average error in ADR units and is the selection objective. RMSE is also in ADR units but emphasizes large misses. Their gap reveals tail sensitivity that one number alone would hide.

### Q12. Is R² of 0.7438 the same as 74.38% accuracy?

No. R² measures reduction in squared error relative to predicting the test target mean. Regression has no universal “accuracy percentage” analogous to classification accuracy.

### Q13. Why did Ridge barely improve OLS?

The result suggests coefficient shrinkage does not solve the main modeling limitation. Nonlinear thresholds and interactions appear more important than linear coefficient variance in this prepared design.

### Q14. Why did the tuned Random Forest lose to the baseline?

The randomized search evaluated only eight combinations, and its best mean CV candidate used stronger regularization/subsampling. That candidate did not generalize as well on the fixed validation partition. Tuning is not guaranteed to improve performance.

### Q15. Does the Random Forest baseline sample random feature subsets?

Not at each split: `max_features=1.0` makes all transformed features eligible. It still bootstraps rows, and the selected tuned comparison examined feature subsampling. This implementation detail is documented rather than hidden.

### Q16. Why use a separate HistGradientBoosting preprocessor?

The shared regression one-hot output is sparse, whereas scikit-learn HGB expects a dense representation and can natively interpret categorical positions. The separate path reuses data policies but supplies ordinal codes plus a categorical mask.

### Q17. Are ordinal category codes treated as ordered numbers?

No. The `categorical_features` mask tells HGB which columns are nominal categorical features. The codes are identifiers for category membership, not quantities.

### Q18. Why was MAE used for hyperparameter selection?

It is directly interpretable in ADR units and less dominated by the 5,400 extreme than squared-error criteria. RMSE and R² are still reported and used as deterministic tie-breakers.

### Q19. Why only three CV folds?

Three group folds provide repeated out-of-fold evidence while keeping the Random Forest search computationally practical. Group integrity was more important than increasing fold count at the cost of prohibitive runtime.

### Q20. Did PCA meet the 95% threshold?

Yes. It retained 525 of 585 prepared dimensions and explained 95.0162% of training variance.

### Q21. Why did PCA hurt prediction despite retaining 95% variance?

PCA preserves input variance, not target information. It also rotates interpretable sparse indicator axes into dense combinations, which can be less suitable for axis-aligned decision trees.

### Q22. How was the final model chosen?

All non-final candidates were sorted by validation MAE, then RMSE, then R². The Random Forest baseline ranked first. That label and its parameters were frozen before the test loader was invoked.

### Q23. Was the final test used for tuning?

No. The validation and PCA workflows do not load it and contain no test fields. The finalizer loads it only after selection, and the saved record reports one evaluation.

### Q24. Why is development performance much better than test performance?

The deep forest can fit training/development patterns closely. Development metrics are in-sample and not estimates of generalization. The held-out test metrics are the honest performance estimate.

### Q25. What are the main remaining error regimes?

Unusual zero-ADR records, high ADR values, and rare feature combinations produce the largest residuals. The final plot also shows some range compression at the upper end.

### Q26. Can extreme ADR rows simply be removed?

Not based only on poor model fit. There is no authoritative project rule proving those rows are invalid. The implementation retains them and reports sensitivity diagnostics transparently.

### Q27. How does saved-model inference avoid training/serving skew?

The artifact contains the fitted transformations and model in one pipeline. The same category replacements, median, encoder vocabulary, column order, and estimator are applied after reload.

### Q28. What happens if an inference field is missing or extra?

Validation fails with a schema error. Correct columns may arrive in another order because the validator reorders them to the frozen schema.

### Q29. What happens for a new category?

The one-hot models ignore it and produce zeros for that feature block; HGB encodes it as the configured unknown value. This prevents crashes but can reduce accuracy for distribution shifts.

### Q30. Why are model artifacts excluded from Git?

They are generated binaries, the final forest is about 69 MB, and the course asks that local artifacts be excluded from the ZIP. Source, parameters, results, and build scripts remain versioned.

### Q31. Do 41 passing tests prove the model is good?

No. They establish software and experimental invariants: leakage controls, schemas, metric correctness, pipeline compatibility, artifact round trips, and result organization. Statistical quality is supported separately by held-out results and diagnostics.

### Q32. Why was one test excluded from the latest safe rerun?

That test explicitly loads the final-test partition to recheck group disjointness. It passed in the reported full suite, and the final record already preserves the audit. Reopening final data for a documentation-only change adds no useful evidence.

### Q33. Is the final artifact guaranteed to work with any scikit-learn version?

No. Serialized estimator compatibility across versions is not guaranteed. The repository pins dependencies and provides a rebuild path from source and frozen parameters.

### Q34. What is the strongest defensible final conclusion?

On the frozen H2 experiment, the leakage-controlled Random Forest generalized substantially better than the linear and dummy baselines, with one-time final-test MAE 11.8631, RMSE 20.0223, and R² 0.7438. The result is reproducible under the documented environment but is not a claim of universal optimality.

---

## Appendix A. Exact model configurations

### A.1 OLS

```text
preprocessor: shared sparse regression preprocessor
estimator: sklearn.linear_model.LinearRegression
```

### A.2 Ridge baseline and winner

```text
preprocessor: shared sparse regression preprocessor
scaler: StandardScaler(with_mean=False)
estimator: Ridge(solver="lsqr")
baseline alpha: 1.0
tuned alpha: 100.0
```

### A.3 Random Forest baseline and tuned candidate

```text
baseline:
  n_estimators=100
  max_depth=None
  min_samples_leaf=1
  max_features=1.0
  max_samples=None
  random_state=42
  n_jobs=-1

tuned candidate:
  n_estimators=100
  max_depth=None
  min_samples_leaf=4
  max_features=0.5
  max_samples=0.8
  random_state=42
  n_jobs=-1
```

### A.4 HistGradientBoosting baseline and tuned candidate

```text
baseline:
  learning_rate=0.1
  max_iter=100
  max_leaf_nodes=31
  min_samples_leaf=20
  l2_regularization=0.0
  random_state=42

tuned candidate:
  learning_rate=0.05
  max_iter=100
  max_leaf_nodes=63
  min_samples_leaf=20
  l2_regularization=1.0
  random_state=42
```

## Appendix B. Evidence files

| Evidence | Repository path |
|---|---|
| Milestone 1 metrics | `outputs/metrics/milestone1_metrics.json` |
| OLS predicted vs actual | `outputs/plots/predicted_vs_actual_validation.png` |
| OLS residual plot | `outputs/plots/residuals_validation.png` |
| OLS residual distribution/Q–Q | `outputs/plots/residual_distribution_validation.png` |
| Milestone 2 validation record | `outputs/regression/milestone2_validation_results.json` |
| Full model comparison | `outputs/regression/milestone2_model_comparison.csv` |
| Model comparison plot | `outputs/regression/milestone2_model_comparison.png` |
| PCA record | `outputs/regression/milestone2_pca_results.json` |
| PCA comparison | `outputs/regression/milestone2_pca_comparison.csv` |
| PCA plot | `outputs/regression/milestone2_pca_comparison.png` |
| Frozen final result | `outputs/regression/milestone2_final_results.json` |
| Final predicted vs actual | `outputs/regression/milestone2_final_predicted_vs_actual.png` |
| Final residual plot | `outputs/regression/milestone2_final_residuals.png` |
| Final residual distribution/Q–Q | `outputs/regression/milestone2_final_residual_distribution.png` |

## Appendix C. Known limitations and future-study boundaries

1. The H2 split is group-random rather than time-forward; temporal transport was not estimated.
2. The source contains a very large ADR extreme and meaningful zero-ADR regimes.
3. `Agent` and `Company` are high-cardinality; rare/unseen categories remain a deployment risk.
4. The Random Forest artifact is relatively large and its latency was not benchmarked as a production service.
5. The search budgets are sufficient for the course comparison but not exhaustive.
6. No external hotel dataset was used, so cross-property generalization is unknown.
7. The final test result has been consumed and must not guide incremental optimization.
8. Fairness and economic-impact analyses were outside the regression rubric and are not claimed.
9. Causal conclusions cannot be drawn from predictive associations.
10. Operational deployment requires a fresh data-contract audit for the exact scoring point.
