# Feature choices — Milestone 1

We assume regression and cancellation predictions happen when a booking is created. Regression predicts ADR; classification predicts IsCanceled. The selected columns and their order are recorded in `src/preprocessing/features.py`.

We use month alone for the first baseline to represent seasonality. We leave year, week and day out initially to keep the calendar representation simple.

We include country, agency and company as categories in the supervised models because booking origin and source may help explain price or cancellation. This is a starting choice, not a measured improvement. We leave them out of K-Means so its groups focus on party composition and stay style.

We exclude final outcomes and later activity from early prediction inputs: final status and its date, eventual room assignment, accumulated booking changes, recorded deposit information and eventual waiting duration. ADR is not a verified initial quote, so it is not a classification input.

The recorded stay details, room choice and requests are not verified creation-time snapshots. We use them as imperfect proxies; these selections do not establish leakage-free inputs. We can revise the baseline choices when training/validation evidence justifies it.
