import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.gui import charts, history
from src.gui.components import headline_numbers, navigate


def trends(data, rate=False):
    months = history.monthly(data)
    fig = go.Figure()
    series = [("Rate", charts.GREEN)] if rate else [
        ("Bookings", charts.GREEN), ("Cancellations", charts.GOLD)]
    for label, color in series:
        fig.add_scatter(x=months.Month, y=months[label], name=label, mode="lines+markers",
                        marker_size=7, line=dict(color=color, width=2.6),
                        fill="tozeroy" if label == "Bookings" else None,
                        fillcolor="rgba(23,76,64,.065)")
    fig.update_xaxes(tickformat="%b %y", tickmode="array" if len(months) <= 12 else "auto",
                     tickvals=months.Month if len(months) <= 12 else None, showgrid=False)
    fig.update_yaxes(rangemode="tozero", tickformat=",.2f" if rate else ",")
    fig.update_layout(hovermode="x unified", showlegend=not rate)
    charts.show(fig, 240 if rate else 270, action="Booking Analytics", key="rates" if rate else "volume")


def mix(data):
    counts = data.Channel.value_counts()
    fig = go.Figure(go.Pie(labels=counts.index, values=counts.values, hole=.75, sort=False,
                           textinfo="none", marker=dict(colors=charts.COLORS, line_width=2,
                                                       line_color="#fffefa"),
                           hovertemplate="%{label}<br>%{value:,} bookings · %{percent}<extra></extra>"))
    fig.update_layout(showlegend=False, annotations=[dict(text=f"<b>{len(data):,}</b><br>bookings",
                                                          showarrow=False, font_size=15)])
    charts.show(fig, 167, action="Booking Analytics", key="mix", compact=True)
    palette = ["#76cda9","#f1c074","#8caced","#ea9075","#c3abe4"] if st.session_state.dark_mode else charts.COLORS
    for i, (name, number) in enumerate(counts.items()):
        share = number / len(data)
        percent = "<0.1%" if share < .001 else f"{share:.1%}"
        st.html(f'<div class="lineitem"><span style="color:{palette[i]}">● &nbsp; {name}</span><b>{percent}</b></div>')


def render():
    data, previous = history.filters("Overview")
    st.caption("Scheduled arrivals  /  Historical sample" + ("  ·  Changes compare the preceding period" if len(previous) else ""))
    headline_numbers(history.summary(data), history.summary(previous) if len(previous) else None)
    left, right = st.columns([1.85, 1])
    with left, st.container(key="panel_demand"):
        st.subheader("Booking activity")
        trends(data)
        peak = history.monthly(data).nlargest(1, "Bookings").iloc[0]
        st.caption(f"{peak.Month:%B %Y} led this period with {peak.Bookings:,} bookings and {peak.Cancellations:,} cancellations.")
        st.button("Explore booking activity →", type="tertiary", on_click=navigate, args=("Booking Analytics",))
    with right, st.container(key="panel_mix"):
        st.subheader("Channel mix")
        mix(data)
    left, right = st.columns([1.85, 1])
    with left, st.container(key="panel_rate"):
        st.subheader("Average daily rate")
        trends(data, rate=True)
        st.caption("Mean recorded rate per booking, including canceled reservations.")
    with right, st.container(key="panel_segments"):
        st.subheader("Market segments")
        share = data.Segment.value_counts(normalize=True).head(5)
        fig = px.bar(x=share.values[::-1], y=share.index[::-1], orientation="h",
                     color_discrete_sequence=[charts.GREEN], labels={"x":"", "y":""})
        fig.update_xaxes(tickformat=".0%")
        charts.show(fig, 220)
        st.button("View guest segments →", type="tertiary", on_click=navigate, args=("Guest Segments",))
    st.caption("Source  ·  55,299 historical training bookings before filters. No live property feed.")
