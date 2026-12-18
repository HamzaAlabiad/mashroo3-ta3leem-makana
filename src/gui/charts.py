import plotly.express as px
import streamlit as st

GREEN = "#174C40"
GOLD = "#B08339"
COLORS = [GREEN, GOLD, "#588879", "#A5523B", "#66677B", "#869074", "#805F45", "#476875"]
px.defaults.color_discrete_sequence = COLORS


def show(fig, height=320, action=None, key=None, compact=False):
    dark = st.session_state.get("dark_mode", False)
    ink = "#e6ede8" if dark else "#394f48"
    if dark:
        replacements = dict(zip(COLORS, ["#76cda9","#f1c074","#8caced","#ea9075","#c3abe4","#bdcc84","#eaac98","#a6bcdb"]))
        for series in fig.data:
            if hasattr(series, "line"):
                series.line.color = replacements.get(series.line.color, series.line.color)
            if not hasattr(series, "marker"):
                continue
            if series.type == "pie":
                series.marker.colors = list(replacements.values())
                series.marker.line.color = "#192925"
            elif isinstance(series.marker.color, str):
                series.marker.color = replacements.get(series.marker.color, series.marker.color)
            elif series.type == "bar" and series.marker.color is not None:
                series.marker.color = [replacements.get(c, c) for c in series.marker.color]
        fig.update_annotations(font_color=ink)
    margins = dict(l=0, r=0, b=0, t=0) if compact else dict(l=42, r=22, b=35, t=13)
    fig.update_layout(height=height, margin=margins, paper_bgcolor="rgba(0,0,0,0)",
                      plot_bgcolor="rgba(0,0,0,0)", font=dict(color=ink, size=12, family="Source Sans, sans-serif"),
                      transition_duration=320, legend=dict(orientation="h", title=None, y=-.18))
    fig.update_yaxes(automargin=True, gridcolor="#384943" if dark else "#eae9e0", zeroline=False)
    fig.update_xaxes(automargin=True)
    event = st.plotly_chart(fig, width="stretch", theme=None, key=key,
                            on_select="rerun" if action else "ignore", selection_mode="points",
                            config={"displaylogo": False, "scrollZoom": False,
                                    "toImageButtonOptions": {"scale": 2}})
    if action and event.selection.points:
        point = event.selection.points[0]
        if key == "mix" and point.get("label"):
            st.session_state.channel = point["label"]
        st.session_state.page = action
        st.rerun()


def ranking(frame, name, metric, percent=False, lower=False):
    data = frame.sort_values(metric, ascending=not lower)
    best = data[metric].iloc[-1]
    fig = px.bar(data, x=metric, y=name, orientation="h", text=metric)
    fig.update_traces(marker_color=[GREEN if x == best else "#92AC9D" for x in data[metric]],
                      texttemplate="%{x:.2%}" if percent else "%{x:.3f}", textposition="outside")
    fig.update_xaxes(range=[0, data[metric].max() * 1.25], title=None,
                     tickformat=".0%" if percent else None)
    fig.update_yaxes(title=None, showgrid=False)
    show(fig, max(235, 35 * len(data)))
