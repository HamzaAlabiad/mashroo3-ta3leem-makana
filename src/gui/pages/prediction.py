import pandas as pd
import streamlit as st

from src.gui import history, results
from src.gui.components import heading, meter, report
from src.gui.inference import form_defaults, predict
from src.gui.labels import CHANNELS, MARKETS, MEALS, label
from src.preprocessing.features import CLASSIFICATION_CATEGORICAL_FEATURES

GROUPS = {
    "Stay": ["ArrivalDateMonth", "LeadTime", "StaysInWeekNights", "StaysInWeekendNights", "ReservedRoomType", "Meal"],
    "Guests": ["Adults", "Children", "Babies", "RequiredCarParkingSpaces", "TotalOfSpecialRequests"],
    "Booking": ["Country", "MarketSegment", "DistributionChannel", "CustomerType", "Agent", "Company"],
    "History": ["IsRepeatedGuest", "PreviousCancellations", "PreviousBookingsNotCanceled"],
}
OPTIONS = {"Meal": MEALS, "MarketSegment": MARKETS, "DistributionChannel": CHANNELS}


def field(name, value, key, training):
    title = label(name)
    if name == "IsRepeatedGuest":
        return st.selectbox(title, [0, 1], index=int(value), format_func=lambda n: "Yes" if n else "No", key=key)
    if name in ("Agent", "Company", "Country"):
        default = "" if value in (None, "NULL") else value
        return st.text_input(title, default, placeholder="Optional", key=key).strip() or "NULL"
    if name in CLASSIFICATION_CATEGORICAL_FEATURES:
        choices = sorted(set(training[name].dropna()) | {value})
        names = OPTIONS.get(name, {})
        return st.selectbox(title, choices, index=choices.index(value),
                            format_func=lambda option: names.get(option, option), key=key)
    return st.number_input(title, min_value=0, value=None if value is None else int(value),
                           step=1, placeholder="Unknown", key=key)


def estimates(result, booking, training):
    probability = result["cancellation_probability"]
    reference = training[(training.ReservedRoomType == booking["ReservedRoomType"]) &
                         (training.ArrivalDateMonth == booking["ArrivalDateMonth"])]
    with st.container(key="panel_estimate"):
        st.caption("ESTIMATED DAILY RATE")
        st.subheader(f"{result['ADR']:,.2f} per night")
        if len(reference):
            st.caption(f"Same room category in {booking['ArrivalDateMonth']} · {reference.ADR.mean():,.2f} average across {len(reference):,} historical bookings.")
        st.divider()
        st.caption("CANCELLATION PROBABILITY")
        st.subheader(f"{probability:.2%}")
        meter(probability, "#CB814D" if result["IsCanceled"] else "#499578")
        st.write("Cancellation more likely" if result["IsCanceled"] else "Booking expected to hold")
        st.caption("A probability above 50% flags a cancellation. This estimate is not a guarantee.")


def render():
    heading("Reservations", "Reservation Insights", "Edit a sample or create a scenario. No changes are sent to a reservation system.")
    training = history.bookings()
    editor, result_col = st.columns([1.65, 1])
    with editor:
        start = st.selectbox("Starting reservation", range(21),
                             index=1, format_func=lambda n: f"Sample {n:02}" if n else "Custom booking")
        reset = st.session_state.get("reset_count", 0)
        if start:
            original = results.read_json(results.ROOT / f"examples/bookings/booking_{start:02}.json")
            example = form_defaults(original)
        else:
            example = form_defaults(results.read_json(results.ROOT / "examples/bookings/booking_01.json"))
            example.update(Adults=2, Agent="NULL", Company="NULL", Country="NULL", LeadTime=30)
        booking = {}
        with st.container(key="panel_reservation"):
            for tab, names in zip(st.tabs(list(GROUPS)), GROUPS.values()):
                with tab:
                    columns = st.columns(2)
                    for index, name in enumerate(names):
                        with columns[index % 2]:
                            booking[name] = field(name, example[name], f"{reset}_{start}_{name}", training)
            first, second = st.columns(2)
            submitted = first.button("Estimate reservation", type="primary", width="stretch")
            if second.button("Reset fields", width="stretch"):
                st.session_state.reset_count = reset + 1
                st.session_state.pop("last_prediction", None)
                st.session_state.pop("scenario", None)
                st.rerun()
    nights = booking["StaysInWeekNights"] + booking["StaysInWeekendNights"]
    guests = booking["Adults"] + (booking["Children"] or 0) + booking["Babies"]
    previous, result = st.session_state.get("last_prediction", (None, None))
    base = st.session_state.get("scenario")
    if submitted:
        if nights < 1 or guests < 1:
            st.warning("Add at least one guest and one night for this reservation.")
            return
        try:
            with st.spinner("Estimating the rate and cancellation probability…"):
                result = predict(booking)
        except FileNotFoundError:
            st.error("One or both prediction models are unavailable. Contact the property administrator to restore them.")
            return
        except ValueError:
            st.error("Check the guest, room and booking details before trying again.")
            return
        st.session_state.last_prediction = (booking, result)
        previous = booking
    with result_col:
        st.subheader(f"{booking['ArrivalDateMonth']}  ·  Room {booking['ReservedRoomType']}")
        stay = " · ".join(f"{n} {unit}" + ("" if n == 1 else "s") for n, unit in
                          [(guests, "guest"), (nights, "night"), (booking["LeadTime"], "day")])
        st.caption(stay + " in advance")
        if previous != booking:
            st.info("Recalculate the estimates for these details." if result else "Enter the reservation details and select Estimate reservation.")
        else:
            estimates(result, booking, training)
            if st.button("Use as comparison", width="stretch"):
                base = (start, booking, result)
                st.session_state.scenario = base
    if base and base[0] == start:
        st.subheader("Scenario comparison")
        if previous != booking or booking == base[1]:
            st.caption("Change a field and estimate again to compare with the saved scenario.")
        else:
            original = base[2]
            change = (result["cancellation_probability"] - original["cancellation_probability"]) * 100
            report(pd.DataFrame([
                ["Daily rate", f"{original['ADR']:.2f}", f"{result['ADR']:.2f}", f"{result['ADR']-original['ADR']:+.2f}"],
                ["Cancellation probability", f"{original['cancellation_probability']:.2%}",
                 f"{result['cancellation_probability']:.2%}", f"{change:+.2f} percentage points"]],
                columns=["Estimate","Saved","Revised","Change"]))
            st.caption("Changed fields · " + ", ".join(label(k) for k in booking if booking[k] != base[1][k]))
            st.caption("Differences reflect historical associations. Changing a reservation may not cause the estimated change.")
    with st.expander("Model reliability and limitations"):
        mae = results.regression_final()["selection"]["validation_metrics"]["mae"]
        f1 = results.classification("validation").query("model == 'catboost' and variant == 'tuned'").iloc[0].f1
        st.write(f"Random Forest · Mean absolute rate error {mae:.2f}. CatBoost · Cancellation F1 {f1:.2%}. Both measures cover 11,966 validation bookings.")
        st.caption("These estimates reflect historical pre-arrival records. The estimated daily rate is neither an optimized quote nor a revenue forecast.")
