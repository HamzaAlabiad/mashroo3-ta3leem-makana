# Data-quality choices — Milestone 1

We keep supervised booking records with these missing-input issues rather than deleting them. Clustering has a separate eligibility rule below.

We replace missing Children values using the median learned from training data. The recorded training median is currently zero, but we do not hard-code zero as the replacement. Validation and later supervised predictions use the training replacement without recalculating it.

We represent Country entries recorded as NULL with an Unknown category. We do not guess the country.

For Agent and Company, NULL means no applicable agency or company. We represent it as Not applicable, separately from unknown information.

We keep the unusually high ADR and baby counts flagged in Hamza's training EDA. We have not confirmed that they are errors, so we do not replace, cap or remove them. Their source RowIds are recorded in `src/preprocessing/data_policies.py` for review, not as model inputs. These are known cases, not a rule for detecting every future outlier.

The original paper also reports H2 maxima of ADR 5,400 and Babies 10. That confirms their presence in the published data, not their correctness. NIST recommends investigating unusual observations rather than simply deleting them. These sources support our initial retain-and-flag approach:

- [Original dataset paper, Table 7](https://pmc.ncbi.nlm.nih.gov/articles/PMC6297060/)
- [NIST: Detection of Outliers](https://itl.nist.gov/div898/handbook/eda/section3/eda35h.htm)

For OLS, we predict the recorded ADR and retain zero-ADR, zero-guest and zero-night bookings. Zero nights raises a question about the target's meaning, but does not prove the exported ADR is wrong. We do not recalculate it or invent a missing target. Classification keeps bookings with a valid IsCanceled label of 0 or 1, including zero-guest and zero-night records.

For K-Means, we analyse bookings with at least one guest and at least one night. Guests are Adults + Children + Babies; nights are StaysInWeekNights + StaysInWeekendNights. Every component must be present, and we check eligibility before imputation. A missing component means the total is unknown, not zero: that booking is excluded from the clustering view with an insufficient-information reason. This exception does not change the supervised Children replacement rule.

This is our chosen clustering population, not a claim that the other records are errors. Eligibility uses no ADR or cancellation outcome. Exclusions create task-specific views without changing raw records, source RowIds or saved partitions. Their reasons and counts must be reported when preprocessing is implemented; overlapping counts must not be added as though they were separate bookings.

OLS and K-Means can be sensitive to extremes. Any later handling comparison must use training/validation evidence, not final test results. We will not remove an otherwise usable cancellation example just because its ADR is questionable.

## Checkpoint status

- Policy decisions and configuration: complete for the Milestone 1 baseline.
- Runtime checks (4 November 2026): configuration imported successfully; known flagged RowIds belonged to training data and matched the raw values. Temporary in-memory checks verified category replacements, preservation of supervised rows and Children median replacement learned from training and reused without refitting.
- Clustering-rule examples rejected zero totals and missing component counts before imputation. Applying the rule in the check selected 54,985 training bookings; this is a training-only check, not a final full-dataset exclusion report.
- Next checkpoint: implement reusable policy application and verify it inside the complete preprocessor. The checks demonstrated the declared rules separately; they did not supply a production cleaning/filtering module.

The raw CSV and saved split membership remain unchanged.
