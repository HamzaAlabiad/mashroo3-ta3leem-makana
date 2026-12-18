import pandas as pd
import plotly.express as px
import streamlit as st

from src.gui import charts, results
from src.gui.components import heading, metrics, table
from src.gui.labels import MEALS, MARKETS, label

SEGMENTS = {
    "E05": {
        "K-Means": ["Multi-adult stays", "Early group bookings", "Solo stays", "Family stays"],
        "Agglomerative": ["Main booking group", "Family stays"],
        "DBSCAN": ["Main booking group", "One-child stays", "Two-child stays"],
    },
    "E04": {
        "K-Means": ["Shorter lead times", "Advance planners", "Family stays"],
        "Agglomerative": ["Main booking group", "Family stays"],
        "DBSCAN": ["Main booking group", "Family stays"],
    },
}


@st.cache_data
def points(study, algorithm):
    folder = results.study_folder(study, algorithm)
    frame = pd.read_csv(results.next_matching(folder / "tuned", "*_pca_points.csv"))
    names = dict(enumerate(SEGMENTS[study][algorithm]))
    names[-1] = "Noise"
    frame["Group"] = frame.Cluster.map(names)
    return frame


def comparisons(study):
    st.subheader("How the methods compare")
    if study == "E05":
        st.write("Agglomerative separates groups most clearly, but places 97.2% of sampled bookings together. "
                 "We use K-Means for planning because it distinguishes four groups across the full history. "
                 "The groups still overlap.")
    else:
        st.write("DBSCAN has the strongest separation on this sample. K-Means covers the full history "
                 "and distinguishes three groups, with daily rate contributing to the distances.")
    common = results.comparison(study)
    count = common.Bookings.iloc[0]
    charts.ranking(common, "Algorithm", "Silhouette")
    table(common, f"{study}_segment_comparison")
    st.caption(f"All methods use the same {count:,} bookings here. Excluding {5000-count} DBSCAN noise points "
               "from the 5,000 sampled bookings can favor DBSCAN. Higher silhouette and lower Davies–Bouldin indicate better separation.")
    with st.expander("Compare results with and without daily rate"):
        rows = []
        for code, title in results.STUDIES.items():
            scores = results.comparison(code).set_index("Algorithm")
            for column in ["Clusters", "Silhouette", "Davies_Bouldin"]:
                scores = scores.rename(columns={column: f"{code} {label(column)}"})
            rows.append(scores.filter(like=code))
            st.caption(f"{title} · {scores.Bookings.iloc[0]:,} comparison bookings")
        table(pd.concat(rows, axis=1).reset_index(), "segmentation_studies")
        st.write("Without daily rate, K-Means separates solo stays from multi-adult stays. "
                 "Each study selects its own settings. Different distance calculations and noise exclusions "
                 "mean the score differences cannot be attributed to price alone.")


def render():
    heading("Historical segmentation", "Guest Segments", "Groups describe reservations. A guest can fall into different groups on different visits.")
    study = results.study_selector()
    algorithm = st.radio("Clustering method", list(results.FOLDERS[study]), horizontal=True)
    folder = results.study_folder(study, algorithm)
    if study == "E05":
        st.caption("11 inputs · Daily rate describes the groups after clustering. It plays no part in assigning bookings.")
    else:
        st.caption("12 inputs · Daily rate helps define the groups, so some price differences are expected.")
    frame = points(study, algorithm)
    names = SEGMENTS[study][algorithm]
    groups = names.copy()
    noise = frame.Cluster.eq(-1).sum()
    if noise:
        groups.append("Noise")
    profiles = pd.read_csv(folder / "analysis/cluster_profiles.csv", nrows=len(names))
    profiles["Cluster"] = profiles.Cluster.astype(str).str.extract(r"(\d+)")[0].astype(int).map(dict(enumerate(names)))
    profiles["Meal"] = profiles.Meal.replace(MEALS)
    profiles["MarketSegment"] = profiles.MarketSegment.replace(MARKETS)
    metrics([(r.Cluster, f"{r.Bookings:,} · {r.PercentOfBookings:.1f}%") for r in profiles.itertuples()])
    with st.container(key="panel_groups"):
        st.subheader("Reservation map")
        selected = st.multiselect("Show groups", groups, default=groups, key=f"{study}_{algorithm}")
        subset = frame[frame.Group.isin(selected)]
        sample = subset.sample(6000, random_state=42) if len(subset) > 6000 else subset
        if len(sample):
            colors = dict(zip(groups, charts.COLORS))
            colors["Noise"] = "#89948e"
            fig = px.scatter(sample, x="PC1", y="PC2", color="Group", hover_data=["RowId"],
                             labels={"PC1":"First component", "PC2":"Second component", "RowId":"Booking reference"},
                             opacity=.62, color_discrete_map=colors, category_orders={"Group": groups})
            fig.update_traces(marker_size=6)
            charts.show(fig, 350)
        st.caption(f"PCA view · {len(sample):,} points shown from {len(subset):,} selected, {len(frame):,} total. Clustering used the full prepared features before projection.")
        st.subheader("Booking profiles")
        table(profiles[profiles.Cluster.isin(selected)], f"{study}_{algorithm}_profiles")
        if "Noise" in selected:
            st.caption(f"{noise} unassigned reservations appear as noise and have no cluster profile.")
    if algorithm == "Agglomerative":
        with st.expander("Hierarchical dendrogram"):
            st.image(str(folder / "tuned/agglomerative_dendrogram.png"))
    with st.expander("Baseline and optimized settings"):
        features = pd.read_csv(folder / "tuned/selected_features.csv").Feature
        st.write(" · ".join(map(label, features)))
        st.caption("Both studies retain the same historical exclusion of one unusually high-rate booking.")
        trials = results.cluster_trials(study, algorithm)
        if algorithm == "K-Means":
            baseline, best = trials[trials.K == 2], trials[trials.BestSilhouette]
            st.caption("Fitted on 78,894 bookings. Silhouette uses 5,000 bookings and Davies–Bouldin uses all eligible bookings.")
        else:
            baseline = pd.read_csv(folder / "baseline/baseline_metrics.csv")
            best = trials[trials.SelectedConfiguration]
            st.caption("Both sampled methods use the same 5,000 bookings. DBSCAN scores exclude noise for each setting.")
        fields = [k for k in baseline if k in best]
        table(pd.concat([baseline[fields].assign(Stage="Baseline"), best[fields].assign(Stage="Optimized")],
                        ignore_index=True).set_index("Stage").reset_index(), f"{study}_{algorithm}_settings")
    comparisons(study)
