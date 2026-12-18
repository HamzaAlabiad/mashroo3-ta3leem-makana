import plotly.express as px
import streamlit as st

from src.gui import charts, history
from src.gui.components import metrics, table
from src.gui.labels import MEALS, label


def render():
    data, _ = history.filters("Booking Analytics")
    st.caption("The period and channel follow your Overview selection. Refine the sample below.")
    market, guest = st.columns(2)
    segment = market.selectbox("Market segment", ["All segments"] + sorted(data.Segment.unique()))
    guests = guest.radio("Guest history", ["All guests", "First visit", "Returning"], horizontal=True)
    if segment != "All segments":
        data = data[data.Segment == segment]
    if guests != "All guests":
        data = data[data.IsRepeatedGuest == int(guests == "Returning")]
    if data.empty:
        st.info("No matches. Try another guest group or market segment.")
        return
    metrics([("Bookings", f"{len(data):,}"), ("Cancellation rate", f"{data.IsCanceled.mean():.1%}"),
             ("Median lead time", f"{data.LeadTime.median():.0f} days"),
             ("Mean stay", f"{data.Nights.mean():.1f} nights")])
    with st.container(key="panel_detail"):
        title, field_col = st.columns([1.3, 1])
        title.subheader("What shapes the booking mix?")
        field = field_col.selectbox("Group reservations by", ["LeadTime", "ADR", "Month", "Nights",
                                   "ReservedRoomType", "Meal", "Segment", "CustomerType", "TotalOfSpecialRequests"],
                                   format_func=label, label_visibility="collapsed")
        display = data.copy()
        display["Outcome"] = data.IsCanceled.map({0:"Kept", 1:"Canceled"})
        display["Meal"] = data.Meal.replace(MEALS)
        fig = px.histogram(display, x=field, color="Outcome", nbins=45, barmode="stack",
                           labels={field:label(field)}, category_orders={"Outcome":["Kept", "Canceled"]})
        fig.update_yaxes(title="Bookings")
        charts.show(fig)
    st.subheader("Market breakdown")
    summary = data.groupby("Segment").agg(Bookings=("LeadTime","size"), Canceled=("IsCanceled","sum"),
                                           Rate=("ADR","mean"), LeadTime=("LeadTime","mean"))
    summary["Cancellation rate (%)"] = 100 * summary.Canceled / summary.Bookings
    table(summary.sort_values("Bookings", ascending=False).reset_index().rename(
        columns={"Rate":"Average daily rate"}), "markets")
    with st.expander("Reservation sample and data quality"):
        sample = display[["Month","Segment","Channel","Meal","Nights","LeadTime","ADR","Outcome"]].head(100).copy()
        sample["Month"] = sample.Month.dt.strftime("%b %Y")
        table(sample, "reservation_sample")
        st.write(f"{data.Children.isna().sum():,} missing child counts · {data.iloc[:, :31].duplicated().sum():,} repeated rows after the first occurrence.")
        st.caption("The original archive contains 79,330 bookings with 31 fields. These views use 55,299 training bookings before filters. Duplicate groups stay together across partitions.")
    with st.expander("How the data is prepared"):
        from src.preprocessing.features import CLASSIFICATION_FEATURES
        st.write("Both predictions use the same 20 recorded pre-arrival fields. They exclude the final status, assigned room, both target values and split identifiers. Parking and request counts can change during a stay’s booking history.")
        st.write("Each fold learns transformations on its own training rows. The rate model keeps numerical units. Standard classifiers scale numerical fields and encode categories. CatBoost handles categories directly.")
        st.caption(" · ".join(map(label, CLASSIFICATION_FEATURES)))
        st.caption("Guest Segments defaults to 11 fields without daily rate. The earlier 12-field study includes it. Both use historical bookings separately from the prediction models.")
