# Feature choices — Milestone 1

We predict ADR and cancellation from the recorded pre-arrival booking snapshot represented by H2, using values extracted relative to the day before scheduled arrival. The selected columns are listed in `src/preprocessing/features.py`.

We use month for seasonality and leave out year, week and day to keep the baseline simple.

Country, agency and company stay as categories in the supervised models because booking origin and source could help explain price or cancellation. We leave them out of K-Means to focus on party composition and stay style.

We exclude final status and its date, eventual room assignment, booking changes, recorded deposits and waiting duration because they can contain later information. ADR is not a verified initial quote, so classification leaves it out too.

The selected values represent the recorded pre-arrival snapshot rather than guaranteed booking-creation values. For canceled bookings, recorded ADR is not evidence of realized revenue.
