# Preprocessing handoff — Milestone 1

Use Python 3.14 with the repository's requirements installed. Run from the repository root.

## Start here

Import the loaders from `src.preprocessing.datasets`:

| Owner | Task | Call |
|---|---|---|
| Nada | OLS: predict ADR | `load_supervised_data("regression")` |
| Abdullah | Logistic: predict cancellation | `load_supervised_data("classification")` |
| Youssef | K-Means: group bookings | `load_clustering_data()` |

## What you receive

The supervised loader returns a dictionary:

| Key | Meaning |
|---|---|
| `X_train`, `X_validation` | Selected booking-input tables; not yet encoded or scaled |
| `y_train`, `y_validation` | Matching answers, aligned by original RowId |
| `preprocessor` | A fresh preparation pipeline; nothing has been fitted |
| `audit_train`, `audit_validation` | Which bookings were kept/excluded, why, and known review flags |
| `groups_train`, `groups_validation` | Duplicate-group IDs for group-aware cross-validation later |

Put `preprocessor` before your model in a scikit-learn Pipeline. Fit the complete pipeline on `X_train`, `y_train`, then predict on `X_validation`. Preparation happens inside that pipeline. Don't fit it separately before cross-validation. When cross-validating, use the returned group IDs with a group-aware splitter.

Abdullah: confirm regularization in your logistic model settings.

The clustering loader returns `X`, `audit` and `preprocessor`. Put `preprocessor` before K-Means in a Pipeline, then fit that pipeline on `X`. This uses eligible bookings across H2: complete counts, at least one guest and one night. Audits and group IDs are not predictors.

## Checks and boundaries

- The loaders use the saved splits and never return supervised final-test inputs.
- They verify the accepted source/split pair from `75cd0a7`. That is the data baseline, not the revision teammates should check out. Changed data values/order stop loading; splits are not regenerated.
- Count excluded bookings with `(~audit["included"]).sum()`; reasons can overlap.

Run the shared checks:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```
