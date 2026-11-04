# Data-quality choices — Milestone 1

For supervised models, we fill missing Children values with the training median and reuse it for validation and new bookings.

Country's literal `NULL` becomes `Unknown` because we don't know the country. For Agent and Company, `NULL` becomes `Not applicable` because no agency or company applies.

We keep the training cases with ADR 5,400 and Babies 9/10 flagged for review. We haven't confirmed errors, so we don't replace, cap or delete them. Their RowIds are in `data_policies.py`, not model inputs. The [original paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC6297060/) reports maxima of ADR 5,400 and Babies 10; [NIST](https://itl.nist.gov/div898/handbook/eda/section3/eda35h.htm) supports investigating unusual values before removing them.

OLS uses recorded ADR, including zero. Both supervised tasks keep zero-guest and zero-night records. Zero nights makes ADR's meaning uncertain, but doesn't prove an error. We don't invent missing targets; cancellation labels must be 0 or 1.

K-Means requires at least one guest and one night:
- Guests = Adults + Children + Babies.
- Nights = weekday + weekend nights.

Every count must be present before imputation; otherwise the total is unknown and the booking stays out of clustering. This defines our analysis, not which bookings are errors. We record exclusion reasons and counts without double-counting overlaps, use no outcomes to select clusters, and preserve raw data, RowIds and saved splits.
