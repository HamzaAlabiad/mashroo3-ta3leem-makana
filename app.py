import logging
from pathlib import Path

import streamlit as st

from src.gui.pages import overview, dataset, comparison, tuning, prediction, clustering

st.set_page_config(page_title="City Hotel · Revenue desk", page_icon=":material/domain:", layout="wide")
st.html(Path(__file__).parent / "src/gui/styles.css")

pages = {
    "Overview": ("grid_view", overview),
    "Booking Analytics": ("query_stats", dataset),
    "Reservation Insights": ("calendar_month", prediction),
    "Guest Segments": ("group", clustering),
    "Model Performance": ("monitoring", comparison),
    "Model Optimization": ("tune", tuning),
}


def navigate(name):
    st.session_state.page = name


current = st.session_state.get("page", "Overview")
if current not in pages:
    current = "Overview"

with st.sidebar:
    st.html('<div class="brand"><div class="crest">CH</div>City Hotel<small>Revenue desk</small></div>')
    sections = {"Overview": "Business", "Model Performance": "Intelligence"}
    for name, (icon, module) in pages.items():
        if name in sections:
            st.html(f'<div class="menu">{sections[name]}</div>')
        st.button(name, icon=f":material/{icon}:", width="stretch",
                  type="primary" if name == current else "tertiary",
                  on_click=navigate, args=(name,))
    st.toggle("Dark mode", key="dark_mode")
    st.html('<div class="foot">City Hotel &nbsp; / &nbsp; Historical view<br>July 2015 – August 2017</div>')

if st.session_state.dark_mode:
    st.html(Path(__file__).parent / "src/gui/dark.css")

try:
    pages[current][1].render()
except Exception:
    logging.exception("Unable to render %s", current)
    st.error("This view is unavailable. Please check the local data and model setup or contact your administrator.")
