import json
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
OUTPUTS = ROOT / "outputs"
CLASSIFICATION = OUTPUTS / "classification" / "cli_suite"
REGRESSION = OUTPUTS / "regression"
CLUSTERS = OUTPUTS / "clustering"
STUDIES = {"E05": "E05 · Without daily rate", "E04": "E04 · With daily rate"}
STUDY_ROOTS = {"E05": CLUSTERS / "E05_reduced_11_features", "E04": CLUSTERS}
FOLDERS = {
    "E05": {"K-Means": "KMeans", "Agglomerative": "Agglomerative", "DBSCAN": "DBSCAN"},
    "E04": {"K-Means": "E04_reduced_12_features", "Agglomerative": "Agglomerative_12_features",
            "DBSCAN": "DBSCAN_12_features"},
}
MODELS = {"logistic_regression": "Logistic Regression", "decision_tree": "Decision Tree",
          "random_forest": "Random Forest", "catboost": "CatBoost"}


@st.cache_data
def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


@st.cache_data
def training_data():
    from src.data.eda import load_training_data
    return load_training_data()


def classification(split):
    frame = pd.read_csv(CLASSIFICATION / f"{split}_comparison.csv")
    frame["Candidate"] = frame.model.map(MODELS) + " · " + frame.variant
    return frame


def regression_final():
    return read_json(REGRESSION / "milestone2_final_results.json")


def study_selector():
    options = list(STUDIES)
    current = st.session_state.get("segment_study", "E05")
    chosen = st.radio("Daily rate in clustering", options, index=options.index(current),
                      format_func=STUDIES.get, horizontal=True, key="study_choice",
                      on_change=remember_study)
    return chosen


def remember_study():
    st.session_state.segment_study = st.session_state.study_choice


def study_folder(study, algorithm):
    return STUDY_ROOTS[study] / FOLDERS[study][algorithm]


def comparison(study):
    path = STUDY_ROOTS[study] / "comparison/performance_comparison.csv"
    frame = pd.read_csv(path)
    frame["Algorithm"] = frame.Algorithm.replace({"KMeans": "K-Means"})
    return frame[["Algorithm", "Bookings", "Clusters", "Silhouette", "Davies_Bouldin",
                  "SmallestCluster", "LargestCluster"]]


def cluster_trials(study, algorithm):
    folder = study_folder(study, algorithm) / "tuned"
    return pd.read_csv(next_matching(folder, "*_tuning_results.csv"))


def next_matching(folder, pattern):
    files = list(folder.glob(pattern))
    if len(files) != 1:
        raise FileNotFoundError(f"Expected one {pattern} in {folder.name}")
    return files[0]
