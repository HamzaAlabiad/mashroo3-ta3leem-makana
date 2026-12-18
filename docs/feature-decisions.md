# Feature choices — Milestone 1

We predict ADR and cancellation from the recorded pre-arrival booking snapshot represented by H2, using values extracted relative to the day before scheduled arrival. The selected columns are listed in `src/preprocessing/features.py`.

We use month for seasonality and leave out year, week and day to keep the baseline simple.

Country, agency and company stay as categories in the supervised models because booking origin and source could help explain price or cancellation. We leave them out of K-Means to focus on party composition and stay style.

We exclude final status and its date, eventual room assignment, booking changes, recorded deposits and waiting duration because they can contain later information. ADR is not a verified initial quote, so classification leaves it out too.

The selected values represent the recorded pre-arrival snapshot rather than guaranteed booking-creation values. For canceled bookings, recorded ADR is not evidence of realized revenue.

## Regression leakage audit — Milestone 2

The regression model predicts the `ADR` value recorded in H2 for a booking at the team's pre-arrival snapshot; it does not predict realized lodging revenue. Canceled bookings can still contain a recorded rate even though no stay occurred, so their target is interpreted as the dataset's recorded booking rate rather than a completed transaction. `ADR` itself is never included among the predictors.

The 20 regression inputs are defensible at this prediction point for the following reasons:

| Inputs | Reason available and relevant before arrival |
|---|---|
| `LeadTime`, `StaysInWeekendNights`, `StaysInWeekNights` | Booking timing and intended stay length are reservation attributes that can influence the recorded rate. |
| `Adults`, `Children`, `Babies` | Recorded party composition is known for the booking and can affect room and rate requirements. |
| `ArrivalDateMonth` | The scheduled month is known before arrival and represents seasonal pricing without using an outcome. |
| `Meal`, `Country`, `MarketSegment`, `DistributionChannel`, `ReservedRoomType`, `Agent`, `Company`, `CustomerType` | These describe the booked product, origin, sales channel, and customer context; none is the current booking's final outcome. |
| `IsRepeatedGuest`, `PreviousCancellations`, `PreviousBookingsNotCanceled` | These are prior-customer history recorded before the current booking outcome, not the current outcome itself. |
| `RequiredCarParkingSpaces`, `TotalOfSpecialRequests` | These are requests attached to the pre-arrival booking snapshot and may describe demand or service level. |

`IsCanceled`, `ReservationStatus`, and `ReservationStatusDate` are excluded because they directly reveal the current booking outcome. `AssignedRoomType`, `BookingChanges`, `DepositType`, and `DaysInWaitingList` are excluded conservatively because their recorded values may reflect later operational decisions or booking-lifecycle updates. Arrival year, week, and day are not labeled as leakage; they were deferred to keep the agreed feature policy stable and comparatively simple.

Experimental separation prevents indirect leakage. The saved split keeps duplicate-row groups within one partition. Preprocessing is part of each fitted model pipeline, so medians, encodings, scales, and category levels are learned only from the training partition or the training fold of three-fold `GroupKFold`. PCA is fitted on training data and then applied to validation data. Hyperparameters and the final model were selected using cross-validation and the held-out validation partition only. The selected configuration was frozen before the final test was evaluated once; the artifact-rebuild command uses combined training and validation data but never loads the final-test partition. The saved inference artifact contains the complete fitted preprocessing-and-model pipeline and enforces the same 20-column schema for new bookings.

## Academic basis and limits

The source-data paper reports that, when available, booking values were recovered from the change log relative to the day before scheduled arrival specifically to reduce future-information leakage [1]. It also defines `ADR` as lodging transactions divided by staying nights [1]. These facts support the recorded pre-arrival prediction point and the cautious target interpretation above, but they do not establish that every H2 field is a booking-creation value or that a canceled booking's recorded ADR is realized revenue. The conservative exclusions therefore remain necessary.

OLS provides an interpretable linear reference, while Ridge addresses instability from non-orthogonal predictors [2]. Random Forest averages randomized trees [3], and gradient boosting builds an additive predictor by sequentially optimizing a loss [4]; these foundations justify evaluating nonlinear ensembles, not assuming that they will outperform on H2. The bounded random searches follow evidence that random sampling can cover influential hyperparameters efficiently [5], while validation selection and a one-time final evaluation address model-selection bias [6]. Duplicate groups remain intact in both held-out splits and cross-validation because structured dependence should be reflected in resampling [7], and every learned transform remains inside the fitted pipeline to avoid target or evaluation leakage [8]. PCA is treated as an unsupervised variance-preserving representation, not a guaranteed predictive improvement [9], so the observed validation degradation is a valid reason to retain the original representation. Residual and predicted-versus-actual plots complement scalar metrics because materially different data patterns can share similar numerical summaries [10]. None of these sources validates this project's reported scores; those claims come only from the tracked experiment records.

High-cardinality identifiers such as `Agent` and `Company` remain an implementation limitation: one-hot encoding preserves their documented categorical meaning but can create a wide, sparse representation, and unseen inference categories map to the encoder's unknown-category behavior. Rare-category pooling is a possible future experiment, not a requirement and not a post-test correction.

### References

1. N. Antonio, A. de Almeida, and L. Nunes, “Hotel booking demand datasets,” *Data in Brief*, vol. 22, pp. 41–49, 2019. [doi:10.1016/j.dib.2018.11.126](https://doi.org/10.1016/j.dib.2018.11.126)
2. A. E. Hoerl and R. W. Kennard, “Ridge Regression: Biased Estimation for Nonorthogonal Problems,” *Technometrics*, vol. 12, no. 1, pp. 55–67, 1970. [doi:10.1080/00401706.1970.10488634](https://doi.org/10.1080/00401706.1970.10488634)
3. L. Breiman, “Random Forests,” *Machine Learning*, vol. 45, pp. 5–32, 2001. [doi:10.1023/A:1010933404324](https://doi.org/10.1023/A:1010933404324)
4. J. H. Friedman, “Greedy Function Approximation: A Gradient Boosting Machine,” *The Annals of Statistics*, vol. 29, no. 5, pp. 1189–1232, 2001. [doi:10.1214/aos/1013203451](https://doi.org/10.1214/aos/1013203451)
5. J. Bergstra and Y. Bengio, “Random Search for Hyper-Parameter Optimization,” *Journal of Machine Learning Research*, vol. 13, pp. 281–305, 2012. [JMLR paper](https://www.jmlr.org/papers/v13/bergstra12a.html)
6. G. C. Cawley and N. L. C. Talbot, “On Over-fitting in Model Selection and Subsequent Selection Bias in Performance Evaluation,” *Journal of Machine Learning Research*, vol. 11, pp. 2079–2107, 2010. [JMLR paper](https://www.jmlr.org/papers/v11/cawley10a.html)
7. D. R. Roberts et al., “Cross-validation strategies for data with temporal, spatial, hierarchical, or phylogenetic structure,” *Ecography*, vol. 40, no. 8, pp. 913–929, 2017. [doi:10.1111/ecog.02881](https://doi.org/10.1111/ecog.02881)
8. S. Kaufman, S. Rosset, C. Perlich, and O. Stitelman, “Leakage in Data Mining: Formulation, Detection, and Avoidance,” *ACM Transactions on Knowledge Discovery from Data*, vol. 6, no. 4, article 15, 2012. [doi:10.1145/2382577.2382579](https://doi.org/10.1145/2382577.2382579)
9. I. T. Jolliffe and J. Cadima, “Principal component analysis: a review and recent developments,” *Philosophical Transactions of the Royal Society A*, vol. 374, article 20150202, 2016. [doi:10.1098/rsta.2015.0202](https://doi.org/10.1098/rsta.2015.0202)
10. F. J. Anscombe, “Graphs in Statistical Analysis,” *The American Statistician*, vol. 27, no. 1, pp. 17–21, 1973. [doi:10.1080/00031305.1973.10478966](https://doi.org/10.1080/00031305.1973.10478966)
