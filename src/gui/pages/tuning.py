import pandas as pd
import plotly.express as px
import streamlit as st

from src.gui import charts, results
from src.gui.components import heading, report, table
from src.gui.labels import setting_rows, short_settings, display_table


def explore(frame, metric, name):
    frame = display_table(frame)
    frame.insert(0, "Trial", range(1, len(frame) + 1))
    fig = px.scatter(frame, x="Trial", y=metric, hover_data=list(frame.columns))
    fig.update_traces(marker_size=11)
    fig.update_xaxes(dtick=1 if len(frame) < 10 else 5)
    charts.show(fig, 255)
    table(frame, name)


def classification():
    records = results.read_json(results.CLASSIFICATION / "records.json")
    model = st.selectbox("Cancellation model", list(results.MODELS), index=3, format_func=results.MODELS.get)
    chosen = next(r for r in records["models"] if r["model"] == model and r["variant"] == "tuned")
    st.subheader("Selected settings")
    report(setting_rows(chosen["parameters"]))
    if model == "catboost":
        st.caption("Targeted search · Weighted trials allowed up to 3,666 out-of-fold false alarms. Validation required a gain of at least 0.50 percentage points in F1 over the tuned forest and at most 800 false alarms.")
    else:
        st.caption("Grid search · Maximize mean cancellation F1 across five group-aware training folds.")
    stages = records["searches"][model]
    stage = st.selectbox("Search stage", stages, index=len(stages)-1, format_func=lambda s:s["title"])
    st.caption(f"{len(stage['trials'])} configurations · {stage['seconds']:.1f} seconds")
    rows = []
    for trial in stage["trials"]:
        score = trial["cv"]["f1"]
        rows.append({"Mean F1": score["mean"], "Deviation": score["std"],
                     "Settings": short_settings(trial["parameters"])})
    explore(pd.DataFrame(rows), "Mean F1", "classifier_search")


def regression():
    models = results.read_json(results.REGRESSION / "milestone2_validation_results.json")["models"]
    name = st.selectbox("Rate model", list(models), format_func=lambda key: models[key]["display_name"])
    selected = models[name]["tuned"]
    st.subheader("Best settings from this search")
    report(setting_rows(selected["best_parameters"]))
    st.caption(f"Grid search · Minimize mean absolute error across three training folds · {selected['search_seconds']:.1f} seconds. The baseline Random Forest performed best on validation.")
    frame = pd.DataFrame(selected["cv_candidates"])
    frame["parameters"] = frame.parameters.map(short_settings)
    st.caption("Trials appear in recorded rank order.")
    explore(frame, "Mean CV MAE", "regression_search")


def clustering():
    study = results.study_selector()
    algorithm = st.selectbox("Algorithm", list(results.FOLDERS[study]))
    trials = results.cluster_trials(study, algorithm)
    selected = trials["BestSilhouette" if algorithm == "K-Means" else "SelectedConfiguration"]
    st.subheader("Selected configuration")
    report(display_table(trials[selected]))
    st.caption(f"{len(trials)} settings tested · {results.STUDIES[study]}")
    if algorithm == "K-Means":
        st.caption("The highest sampled silhouette selects the group count. All 78,894 bookings contribute to fitting.")
    else:
        st.caption("Selection considers separation and group size on 5,000 bookings. DBSCAN also considers noise coverage.")
    explore(trials, "Silhouette", "cluster_search")


def render():
    heading("Intelligence", "Model Optimization", "Review the settings tested for each task and the evidence behind the final selection.")
    views = {"Cancellation": classification, "Daily rate": regression, "Segmentation": clustering}
    task = st.radio("Study", list(views), horizontal=True, label_visibility="collapsed")
    with st.container(key="panel_tuning"):
        views[task]()
