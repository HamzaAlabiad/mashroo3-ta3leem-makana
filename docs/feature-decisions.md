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
