import streamlit as st

from src.classification.cli import artifact_path, load_prediction_model
from src.classification.predict import predict_booking, prepare_booking
from src.regression.artifact import load_regression_artifact, predict_frame
from src.regression.finalize_milestone2 import ARTIFACT_PATH


def artifact_stamp(path, command):
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path.name}. From the project root run {command}")
    return path.stat().st_mtime_ns


@st.cache_resource
def load_catboost(stamp):
    artifact = load_prediction_model("catboost", "tuned")
    if artifact["selected_candidate"] != "catboost_tuned" or artifact.get("threshold", 0.5) != 0.5:
        raise ValueError("Unexpected classifier or cutoff. Rebuild tuned CatBoost.")
    return artifact


def classifier_stamp():
    return artifact_stamp(artifact_path("catboost_tuned"),
                          "python main.py train --model catboost --variant tuned")


@st.cache_resource
def load_forest(stamp):
    return load_regression_artifact(ARTIFACT_PATH)


def form_defaults(booking):
    fields = prepare_booking(booking).iloc[0].to_dict()
    fields["Children"] = booking.get("Children")
    return fields


def predict(booking):
    frame = prepare_booking(booking)
    classifier = load_catboost(classifier_stamp())
    stamp = artifact_stamp(ARTIFACT_PATH, "python -m scripts.build_milestone2_artifact")
    regressor = load_forest(stamp)
    result = predict_booking(booking, classifier)
    result["ADR"] = float(predict_frame(regressor, frame)[0])
    return result


@st.cache_data
def validation_curves(stamp):
    from sklearn.metrics import precision_recall_curve, roc_curve, confusion_matrix
    from src.preprocessing.datasets import load_supervised_data
    from src.gui.results import CLASSIFICATION, read_json

    data = load_supervised_data("classification")
    y = data["y_validation"]
    scores = load_catboost(stamp)["pipeline"].predict_proba(data["X_validation"])[:, 1]
    records = read_json(CLASSIFICATION / "records.json")["models"]
    winner = next(r for r in records if r["model"] == "catboost" and r["variant"] == "tuned")
    if confusion_matrix(y, scores > 0.5).tolist() != winner["validation"]["confusion_matrix"]:
        raise ValueError("Local classifier does not match the recorded validation matrix.")
    precision, recall, _ = precision_recall_curve(y, scores)
    fpr, tpr, _ = roc_curve(y, scores)
    return fpr, tpr, recall, precision
