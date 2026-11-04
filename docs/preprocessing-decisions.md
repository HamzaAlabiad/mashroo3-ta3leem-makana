# Preprocessing choices — Milestone 1

## Encoding

We use one-hot encoding for the categorical columns selected in `features.py`. The functions in `src/preprocessing/encoding.py` create a new categorical transformer for each task, which has not yet learned categories from data. Importing the module does not read data or learn categories.

For OLS, we drop the first category column as a reference to avoid the redundancy of keeping every category indicator alongside an intercept. For logistic regression, we keep every category column for an intended regularized baseline. The classification owner still needs to confirm regularization in the model settings; this choice is not universally best for every logistic model.

K-Means keeps every category column so that distinct known categories within a field have equal distances. This does not guarantee equal weighting between categorical and numerical fields.

An unfamiliar category becomes all zeros for that field rather than stopping prediction. In the OLS representation, that is indistinguishable from the reference category. For K-Means, an all-zero block does not preserve the distances between known categories. These are baseline limitations. Missing-value labels such as Unknown and Not applicable follow the separate data policies and must be applied before encoding.

These transformers select categorical columns only; `remainder="drop"` leaves out everything else. Their output is a numerical array or sparse matrix, not a full model-input table. The complete preprocessor must combine it with prepared numerical inputs after applying the agreed handling and eligibility rules.

Supervised categories must be learned from training data only, including within each training fold when cross-validating. Validation and prediction reuse the fitted transformer. Clustering fitting uses its eligible analysis records separately. Assembly must preserve column names for selection and consistent value types within each categorical column.

[OneHotEncoder settings](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.OneHotEncoder.html)

## Checkpoint status

- Encoding constructors and column selection: written and statically reviewed by Atlas and Nyx; Hera reviewed the wording. No blocking code defect was found by that review.
- Model-owner confirmation: regularization for the intended logistic baseline remains to be confirmed when setting up that model.
- Runtime verification (4 November 2026): passed. Checks fitted the supervised categorical transformers on 55,299 training bookings and transformed 11,966 validation bookings without refitting. The clustering transformer was checked on 54,985 eligible training bookings and an eligible validation subset, not the full final clustering analysis population.
- Checked: fresh unfitted objects, expected columns and output widths, finite values, row order, unfamiliar categories, unchanged learned categories during validation and in-memory save/load. The categorical output widths were 575 for OLS, 585 for classification and 11 for clustering.
- OLS validation produced the documented warning for previously unseen Country, Agent and Company categories; those blocks became zeros and transformation succeeded.
- Data and environment checks: pinned dependency versions matched, saved split membership and duplicate grouping passed checks, and raw CSV/split-file hashes were unchanged. No final-test fitting/evaluation, model training or saved model artifacts were involved.
- Full preprocessing checkpoint: incomplete. Production policy application, numerical preparation/scaling, combination of both branches and integrated checks are still required. The runtime checks exercised policies in temporary in-memory examples; they did not create a reusable cleaning implementation.
