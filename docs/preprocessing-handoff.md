# Preprocessing handoff — Milestone 1

From the repository root, import `load_supervised_data` or `load_clustering_data` from `src.preprocessing.datasets`.

The loaders check the source and saved split against the accepted pair from commit `75cd0a7`. Changed cell values or row order stop loading; CSV line-ending differences are allowed. They never regenerate splits.

## Regression and classification

Call `load_supervised_data("regression")` or `load_supervised_data("classification")`. The returned dictionary contains:

- `X_train`, `y_train`, `X_validation`, `y_validation`: named inputs and matching targets, indexed by original RowId.
- `groups_train`, `groups_validation`: saved duplicate-group IDs for group-aware cross-validation later.
- `audit_train`, `audit_validation`: one row per input booking, including exclusions and known review flags.
- `preprocessor`: a new, unfitted preparation pipeline.

Put that preprocessor before your model in a scikit-learn Pipeline. Fit on training data only. Validation uses the fitted pipeline. Do not fit preprocessing separately before cross-validation. The loader does not expose final-test inputs.

The classification owner still needs to confirm regularization for the agreed logistic baseline.

## Clustering

Call `load_clustering_data()`. It returns `X`, `audit` and an unfitted `preprocessor` for eligible bookings across H2. Eligibility is checked before imputation and uses no outcomes.

The audit's `included` column counts bookings once; exclusion reasons can overlap. Source-specific flags require explicitly supplied source IDs, which these loaders provide. Audits and group IDs are not model inputs.

Run checks from the repository root:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```
