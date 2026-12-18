"""Calendar and channel controls shared by the two historical views."""
import pandas as pd
import streamlit as st

from src.gui.results import training_data
from src.gui.labels import CHANNELS, MARKETS

PERIODS = {
    "Mar – Aug 2017": ("2017-03", 6),
    "Jun – Aug 2017": ("2017-06", 3),
    "Jan – Dec 2016": ("2016-01", 12),
    "All available dates": ("2015-07", 26),
}
@st.cache_data
def bookings():
    data = training_data()
    text = data.ArrivalDateYear.astype(str) + "-" + data.ArrivalDateMonth
    data["Month"] = pd.to_datetime(text, format="%Y-%B")
    data["Channel"] = data.DistributionChannel.replace(CHANNELS)
    data["Segment"] = data.MarketSegment.replace(MARKETS)
    data["Nights"] = data.StaysInWeekendNights + data.StaysInWeekNights
    return data


def periods(data, period, channel):
    start, months = PERIODS[period]
    start = pd.Timestamp(start)
    if channel != "All channels":
        data = data[data.Channel == channel]
    offset = pd.DateOffset(months=months)
    current = data[(data.Month >= start) & (data.Month < start + offset)]
    previous = data[(data.Month >= start - offset) & (data.Month < start)]
    if start - offset < pd.Timestamp("2015-07-01"):
        previous = previous.iloc[:0]
    return current, previous


def filters(title):
    data = bookings()
    title_col, dates, channels = st.columns([2.2, 1.15, 1.15], vertical_alignment="center")
    title_col.title(title)
    options = ["All channels"] + sorted(data.Channel.unique())
    period = dates.selectbox("Arrival period", list(PERIODS),
                             index=list(PERIODS).index(st.session_state.get("period", next(iter(PERIODS)))),
                             label_visibility="collapsed")
    channel = channels.selectbox("Distribution channel", options,
                                index=options.index(st.session_state.get("channel", options[0])),
                                label_visibility="collapsed")
    st.session_state.update(period=period, channel=channel)
    current, previous = periods(data, period, channel)
    if current.empty:
        st.info("No bookings for these filters. Select another channel or period.")
        st.stop()
    return current, previous


def summary(frame):
    return len(frame), frame.ADR.mean(), frame.IsCanceled.mean(), frame.LeadTime.mean()


def monthly(data):
    return data.groupby("Month").agg(Bookings=("IsCanceled", "size"),
                                     Cancellations=("IsCanceled", "sum"),
                                     Rate=("ADR", "mean")).reset_index()
