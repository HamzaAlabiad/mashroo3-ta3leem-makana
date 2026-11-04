# Data-quality choices — Milestone 1

We keep bookings with these missing-input issues rather than deleting them.

We replace missing Children values using the median learned from training data. The recorded training median is currently zero, but we do not hard-code zero as the replacement. Validation and later supervised predictions use the training replacement without recalculating it.

We represent Country entries recorded as NULL with an Unknown category. We do not guess the country.

For Agent and Company, NULL means no applicable agency or company. We represent it as Not applicable, separately from unknown information.

We keep the unusually high ADR and baby counts flagged in Hamza's training EDA. We have not confirmed that they are errors, so we do not replace, cap or remove them. Their source RowIds are recorded in `src/preprocessing/data_policies.py` for review, not as model inputs. These are known cases, not a rule for detecting every future outlier.

The original paper also reports H2 maxima of ADR 5,400 and Babies 10. That confirms their presence in the published data, not their correctness. NIST recommends investigating unusual observations rather than simply deleting them. These sources support our initial retain-and-flag approach:

- [Original dataset paper, Table 7](https://pmc.ncbi.nlm.nih.gov/articles/PMC6297060/)
- [NIST: Detection of Outliers](https://itl.nist.gov/div898/handbook/eda/section3/eda35h.htm)

We retain zero ADR rather than treating zero as missing. The treatment of zero-guest and zero-night bookings remains open, particularly whether our clustering should cover all bookings or only bookings with at least one guest and at least one night.

OLS and K-Means can be sensitive to extremes. Any later handling comparison must use training/validation evidence, not final test results. We will not remove an otherwise usable cancellation example just because its ADR is questionable.

These are configuration choices only; these policies have not yet been applied or tested. The raw CSV and saved split membership remain unchanged.
