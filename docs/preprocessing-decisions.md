# Preprocessing choices — Milestone 1

## Encoding

We apply the category replacements before encoding. OLS drops one category per field as a reference. Logistic regression keeps all categories for a regularized baseline. K-Means keeps them all so distinct known categories within a field have equal distances. All three use one-hot encoding.

Unseen categories become zeros. For OLS, that looks like the reference category; for K-Means, it changes distances relative to known categories. We accept these limitations for the baseline.

## Numerical inputs

OLS keeps the original units. Logistic regression and K-Means use StandardScaler on numerical inputs only. We don't scale ADR or one-hot columns. Standardization doesn't remove outliers or guarantee equal importance between numerical and categorical fields.

The numerical code follows the [missing-value rules](data-quality-decisions.md). Entirely missing training Children is rejected because no median can be learned; later missing Children uses the fitted median. Other missing numerical inputs, nonnumeric values and infinities are rejected.

Supervised medians, scales and categories are learned from training data only, including within cross-validation folds. Validation and prediction reuse them. K-Means uses eligible analysis records, with eligibility checked before numerical preparation.

Settings: [OneHotEncoder](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.OneHotEncoder.html), [StandardScaler](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.StandardScaler.html).

## Current status

- **Done:** feature/policy configuration and numerical/categorical components checked. Runtime checks passed, including their combination in memory and save/load. No final-test fitting or evaluation.
- **Still needed:** reusable policy application, eligibility reporting, final assembly and teammate handoff.
- **Confirm with classification owner:** regularization in the logistic model settings.
